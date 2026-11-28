// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Direct Apple AIR bitcode -> `naga::Module` IR translator (`air2naga`).
//!
//! Emits validated Naga IR directly from decoded Apple AIR compute kernels,
//! unlocking both WebGPU WGSL (`naga::back::wgsl`) and SPIR-V (`naga::back::spv`)
//! from a single pure-Rust, zero-LLVM frontend.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::num::NonZeroU32;

use air2_core::air_ir::{
    AirBasicBlock, AirBuiltin, AirConst, AirFunction, AirInst, AirModule, AirType, AirValue,
    AirValueKind, AtomicRmwOp, BinOp, BlockId, CastOp, CmpPred, FuncConstMeta, KernelArgMeta,
    TypeId, UnOp, ValueId,
};
use air2_core::cfg::{CfgInfo, StructuredNode};
use air2_core::error::AirError;

const MAX_WORKGROUP_BYTES: u32 = 32 * 1024;
const MAX_ALLOCA_BYTES: u32 = 16 * 1024;
const MAX_TOTAL_ALLOCA_BYTES: u32 = 64 * 1024;
const MAX_TOTAL_CONST_GLOBAL_WORDS: usize = 65_536;
const MAX_NAGA_EXPRS: usize = 131_072;
const MAX_UNROLLED_AGG_ELEMS: usize = 4096;
const MAX_INLINE_CALLS: usize = 64;
const MAX_INLINED_INSTS: usize = 32_768;
const MAX_MEMOP_UNROLL_BYTES: u32 = 4096;
const MAX_RECURSION_DEPTH: u32 = 24;

type PendingInlineCall = (usize, usize, usize, Option<ValueId>, Vec<ValueId>);
type PhiBlockEntry = (ValueId, TypeId, Vec<(ValueId, BlockId)>);

/// Concrete specialization value for a Metal `[[function_constant(N)]]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FunctionConstantValue {
    Bool(bool),
    U32(u32),
    I32(i32),
    F32(f32),
}

/// Compilation options for `air2naga`.
#[derive(Debug, Clone)]
pub struct CompileOptions {
    /// Entry point workgroup size (`@workgroup_size(x, y, z)`).
    pub workgroup_size: [u32; 3],
    /// Concrete specialization values keyed by Metal `[[function_constant(N)]]` index.
    pub function_constants: BTreeMap<u32, FunctionConstantValue>,
    /// If true, function constants NOT present in `function_constants` are emitted
    /// as WGSL `@id(N) override` declarations (pipeline-overridable in WebGPU).
    /// If false, unspecified function constants default to zero (`false`/`0u`/`0.0`).
    pub emit_overrides_for_unspecified: bool,
    /// Size in bytes allocated for dynamic `[[threadgroup(N)]]` kernel pointer parameters.
    pub dynamic_threadgroup_bytes: u32,
    /// Bind group index for buffer bindings (`@group(bind_group) @binding(slot)`).
    pub bind_group: u32,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            workgroup_size: [64, 1, 1],
            function_constants: BTreeMap::new(),
            emit_overrides_for_unspecified: false,
            dynamic_threadgroup_bytes: 16 * 1024,
            bind_group: 0,
        }
    }
}

/// Metadata describing a storage buffer binding emitted in the Naga module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferBindingInfo {
    pub group: u32,
    pub binding: u32,
    pub read_only: bool,
    pub atomic: bool,
}

/// Result of lowering a compute kernel from Apple AIR into validated Naga IR.
#[derive(Debug, Clone)]
pub struct LoweredKernel {
    pub entry_point: String,
    pub workgroup_size: [u32; 3],
    pub bindings: Vec<BufferBindingInfo>,
    pub function_constants: Vec<u32>,
    pub module: naga::Module,
    pub module_info: naga::valid::ModuleInfo,
}

/// Lower a single Apple AIR compute kernel to a validated `naga::Module`.
pub fn lower_kernel(
    air: &AirModule,
    kernel_name: &str,
    options: &CompileOptions,
) -> Result<LoweredKernel, AirError> {
    if options.workgroup_size[0] == 0
        || options.workgroup_size[1] == 0
        || options.workgroup_size[2] == 0
    {
        return Err(AirError::Lower(
            "workgroup_size components must be non-zero".to_string(),
        ));
    }

    let (fn_idx, arg_meta) = air.find_kernel(kernel_name)?;
    let raw_func = &air.functions[fn_idx];
    if raw_func.is_proto || raw_func.blocks.is_empty() {
        return Err(AirError::Lower(format!(
            "kernel '{kernel_name}' has no body"
        )));
    }

    // Inline any helper function calls inside the module (bounded) and simplify
    // correlated loop-cleanup diamonds before CFG structurization.
    let mut func = inline_helpers(air, raw_func)?;
    air2_core::cfg::simplify_correlated_branches(&mut func);
    let fc_map = air.parse_function_constants()?;

    let mut ctx = LowerCtx::new(air, &func, &arg_meta, &fc_map, options)?;
    ctx.build_module()?;

    // Validate the constructed Naga IR with full ValidationFlags.
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        ctx.used_capabilities,
    );
    if ctx
        .used_capabilities
        .contains(naga::valid::Capabilities::SUBGROUP)
    {
        validator
            .subgroup_stages(naga::valid::ShaderStages::COMPUTE)
            .subgroup_operations(naga::valid::SubgroupOperationSet::all());
    }
    let module_info = validator
        .validate(&ctx.module)
        .map_err(|e| AirError::Validate(e.emit_to_string("")))?;

    Ok(LoweredKernel {
        entry_point: ctx.entry_point_name,
        workgroup_size: options.workgroup_size,
        bindings: ctx.binding_infos,
        function_constants: ctx.used_fc_ids.into_iter().collect(),
        module: ctx.module,
        module_info,
    })
}

/// Inline non-declaration helper functions called by the kernel (bounded and cycle-safe).
fn inline_helpers(air: &AirModule, root: &AirFunction) -> Result<AirFunction, AirError> {
    let mut func = root.clone();
    let mut total_insts: usize = func.blocks.iter().map(|b| b.insts.len()).sum();
    let mut inlined_count_per_fn: HashMap<usize, usize> = HashMap::new();

    for _step in 0..MAX_INLINE_CALLS {
        let mut found_call: Option<PendingInlineCall> = None;
        'outer: for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let AirInst::Call {
                    result,
                    callee,
                    args,
                    ..
                } = inst
                {
                    if let Ok(AirValue {
                        kind: AirValueKind::Function(callee_idx),
                        ..
                    }) = air.resolve_value(&func, *callee)
                    {
                        let cf = &air.functions[*callee_idx];
                        if !cf.is_proto && !cf.blocks.is_empty() {
                            if cf.value_id == func.value_id {
                                return Err(AirError::Lower(
                                    "recursive call to compute kernel is unsupported".to_string(),
                                ));
                            }
                            let c_uses = inlined_count_per_fn.entry(*callee_idx).or_insert(0);
                            if *c_uses >= 16 {
                                return Err(AirError::Lower(format!(
                                    "recursive or excessive helper inlining for '{}'",
                                    cf.name
                                )));
                            }
                            *c_uses += 1;
                            found_call = Some((bi, ii, *callee_idx, *result, args.clone()));
                            break 'outer;
                        }
                    }
                }
            }
        }
        let Some((call_bi, call_ii, callee_idx, call_res, call_args)) = found_call else {
            break;
        };

        let callee = &air.functions[callee_idx];
        let callee_insts: usize = callee.blocks.iter().map(|b| b.insts.len()).sum();
        total_insts = total_insts.saturating_add(callee_insts);
        if total_insts > MAX_INLINED_INSTS {
            return Err(AirError::Lower(
                "inlined instruction budget exceeded".to_string(),
            ));
        }

        // Split caller block at `call_ii`.
        let tail_insts = func.blocks[call_bi].insts.split_off(call_ii + 1);
        func.blocks[call_bi].insts.pop(); // remove Call

        let cont_bi = func.blocks.len();
        let callee_block_base = cont_bi + 1;
        func.blocks.push(AirBasicBlock { insts: tail_insts });

        // Update any PHI nodes referencing `call_bi` to now reference `cont_bi`.
        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                if let AirInst::Phi { incoming, .. } = inst {
                    for (_, pred_b) in incoming.iter_mut() {
                        if *pred_b == call_bi {
                            *pred_b = cont_bi;
                        }
                    }
                }
            }
        }

        // Map callee local ValueIds -> caller ValueIds.
        let mut val_map: HashMap<ValueId, ValueId> = HashMap::new();
        for (ai, &arg_v) in call_args.iter().enumerate() {
            if ai < callee.param_tys.len() {
                val_map.insert(callee.arg_value_base + ai, arg_v);
            }
        }
        let local_base = air.module_values.len() + func.local_values.len();
        for (li, lv) in callee.local_values.iter().enumerate() {
            let old_id = air.module_values.len() + li;
            if val_map.contains_key(&old_id) {
                continue;
            }
            let new_id = local_base + (func.local_values.len() - (local_base - air.module_values.len()));
            func.local_values.push(lv.clone());
            val_map.insert(old_id, new_id);
        }

        let remap_val = |v: ValueId| -> ValueId { val_map.get(&v).copied().unwrap_or(v) };
        let remap_blk = |b: BlockId| -> BlockId { callee_block_base + b };

        let mut ret_incoming: Vec<(ValueId, BlockId)> = Vec::new();
        for (cbi, cbb) in callee.blocks.iter().enumerate() {
            let mut new_insts = Vec::with_capacity(cbb.insts.len());
            for inst in &cbb.insts {
                match inst {
                    AirInst::Ret { val } => {
                        if let Some(rv) = val {
                            ret_incoming.push((remap_val(*rv), callee_block_base + cbi));
                        }
                        new_insts.push(AirInst::Br { dest: cont_bi });
                    }
                    other => new_insts.push(remap_inst(other, &remap_val, &remap_blk)),
                }
            }
            func.blocks.push(AirBasicBlock { insts: new_insts });
        }

        // Jump from caller split block to callee entry block.
        func.blocks[call_bi].insts.push(AirInst::Br {
            dest: callee_block_base,
        });

        // Wire return value into `call_res` via PHI at start of `cont_bi`.
        if let Some(res_id) = call_res {
            if !ret_incoming.is_empty() {
                let res_ty = callee.ret_ty;
                func.blocks[cont_bi].insts.insert(
                    0,
                    AirInst::Phi {
                        result: res_id,
                        ty: res_ty,
                        incoming: ret_incoming,
                    },
                );
            }
        }
    }
    Ok(func)
}

fn remap_inst(
    inst: &AirInst,
    rv: &impl Fn(ValueId) -> ValueId,
    rb: &impl Fn(BlockId) -> BlockId,
) -> AirInst {
    match inst {
        AirInst::BinOp {
            result,
            ty,
            op,
            lhs,
            rhs,
        } => AirInst::BinOp {
            result: rv(*result),
            ty: *ty,
            op: *op,
            lhs: rv(*lhs),
            rhs: rv(*rhs),
        },
        AirInst::UnOp {
            result,
            ty,
            op,
            operand,
        } => AirInst::UnOp {
            result: rv(*result),
            ty: *ty,
            op: *op,
            operand: rv(*operand),
        },
        AirInst::Cast {
            result,
            ty,
            op,
            operand,
        } => AirInst::Cast {
            result: rv(*result),
            ty: *ty,
            op: *op,
            operand: rv(*operand),
        },
        AirInst::Cmp {
            result,
            ty,
            pred,
            lhs,
            rhs,
        } => AirInst::Cmp {
            result: rv(*result),
            ty: *ty,
            pred: *pred,
            lhs: rv(*lhs),
            rhs: rv(*rhs),
        },
        AirInst::Select {
            result,
            ty,
            cond,
            true_val,
            false_val,
        } => AirInst::Select {
            result: rv(*result),
            ty: *ty,
            cond: rv(*cond),
            true_val: rv(*true_val),
            false_val: rv(*false_val),
        },
        AirInst::Load {
            result,
            ty,
            ptr,
            align,
        } => AirInst::Load {
            result: rv(*result),
            ty: *ty,
            ptr: rv(*ptr),
            align: *align,
        },
        AirInst::Store { ptr, val, align } => AirInst::Store {
            ptr: rv(*ptr),
            val: rv(*val),
            align: *align,
        },
        AirInst::Gep {
            result,
            ty,
            source_elem_ty,
            base,
            indices,
        } => AirInst::Gep {
            result: rv(*result),
            ty: *ty,
            source_elem_ty: *source_elem_ty,
            base: rv(*base),
            indices: indices.iter().map(|&x| rv(x)).collect(),
        },
        AirInst::Alloca {
            result,
            ty,
            alloc_ty,
            count,
        } => AirInst::Alloca {
            result: rv(*result),
            ty: *ty,
            alloc_ty: *alloc_ty,
            count: rv(*count),
        },
        AirInst::Phi {
            result,
            ty,
            incoming,
        } => AirInst::Phi {
            result: rv(*result),
            ty: *ty,
            incoming: incoming.iter().map(|&(v, b)| (rv(v), rb(b))).collect(),
        },
        AirInst::Call {
            result,
            ty,
            callee,
            args,
        } => AirInst::Call {
            result: result.map(rv),
            ty: *ty,
            callee: rv(*callee),
            args: args.iter().map(|&x| rv(x)).collect(),
        },
        AirInst::ExtractElement {
            result,
            ty,
            vec,
            index,
        } => AirInst::ExtractElement {
            result: rv(*result),
            ty: *ty,
            vec: rv(*vec),
            index: rv(*index),
        },
        AirInst::InsertElement {
            result,
            ty,
            vec,
            elem,
            index,
        } => AirInst::InsertElement {
            result: rv(*result),
            ty: *ty,
            vec: rv(*vec),
            elem: rv(*elem),
            index: rv(*index),
        },
        AirInst::ShuffleVector {
            result,
            ty,
            v1,
            v2,
            mask,
        } => AirInst::ShuffleVector {
            result: rv(*result),
            ty: *ty,
            v1: rv(*v1),
            v2: rv(*v2),
            mask: rv(*mask),
        },
        AirInst::ExtractValue {
            result,
            ty,
            agg,
            indices,
        } => AirInst::ExtractValue {
            result: rv(*result),
            ty: *ty,
            agg: rv(*agg),
            indices: indices.clone(),
        },
        AirInst::InsertValue {
            result,
            ty,
            agg,
            elem,
            indices,
        } => AirInst::InsertValue {
            result: rv(*result),
            ty: *ty,
            agg: rv(*agg),
            elem: rv(*elem),
            indices: indices.clone(),
        },
        AirInst::Freeze { result, ty, val } => AirInst::Freeze {
            result: rv(*result),
            ty: *ty,
            val: rv(*val),
        },
        AirInst::AtomicRmw {
            result,
            ty,
            op,
            ptr,
            val,
        } => AirInst::AtomicRmw {
            result: rv(*result),
            ty: *ty,
            op: *op,
            ptr: rv(*ptr),
            val: rv(*val),
        },
        AirInst::Fence => AirInst::Fence,
        AirInst::Ret { val } => AirInst::Ret { val: val.map(rv) },
        AirInst::Br { dest } => AirInst::Br { dest: rb(*dest) },
        AirInst::CondBr {
            cond,
            true_dest,
            false_dest,
        } => AirInst::CondBr {
            cond: rv(*cond),
            true_dest: rb(*true_dest),
            false_dest: rb(*false_dest),
        },
        AirInst::Switch {
            cond,
            default_dest,
            cases,
        } => AirInst::Switch {
            cond: rv(*cond),
            default_dest: rb(*default_dest),
            cases: cases.iter().map(|&(c, d)| (c, rb(d))).collect(),
        },
        AirInst::Unreachable => AirInst::Unreachable,
    }
}

/// Backing storage classification for a pointer value in `air2naga`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PtrBase {
    Storage {
        global: naga::Handle<naga::GlobalVariable>,
        atomic: bool,
        read_only: bool,
    },
    Workgroup {
        global: naga::Handle<naga::GlobalVariable>,
        atomic: bool,
    },
    PrivateConst {
        global: naga::Handle<naga::GlobalVariable>,
    },
    Local {
        local: naga::Handle<naga::LocalVariable>,
    },
    FuncConst(u32),
    Null,
}

#[derive(Debug, Clone, Copy)]
enum ByteOffset {
    Const(u32),
    /// Byte offset equal to `word_idx * 4` (guaranteed 4-byte aligned, avoids `* 4 >> 2`).
    WordDynamic(naga::Handle<naga::Expression>),
    Dynamic(naga::Handle<naga::Expression>),
}

#[derive(Debug, Clone, Copy)]
struct PtrInfo {
    base: PtrBase,
    offset: ByteOffset,
}

#[derive(Debug, Clone, Copy)]
struct PtrPhiVar {
    base: PtrBase,
    offset_var: naga::Handle<naga::LocalVariable>,
}

struct LowerCtx<'a> {
    air: &'a AirModule,
    func: &'a AirFunction,
    arg_meta: &'a [KernelArgMeta],
    fc_map: &'a BTreeMap<ValueId, FuncConstMeta>,
    options: &'a CompileOptions,

    module: naga::Module,
    naga_fn: naga::Function,
    entry_point_name: String,
    used_capabilities: naga::valid::Capabilities,
    binding_infos: Vec<BufferBindingInfo>,
    used_fc_ids: BTreeSet<u32>,

    // Cached common Naga types.
    ty_u32: naga::Handle<naga::Type>,
    ty_f32: naga::Handle<naga::Type>,
    ty_bool: naga::Handle<naga::Type>,
    ty_vec3_u32: naga::Handle<naga::Type>,
    ty_vec2_f32: naga::Handle<naga::Type>,
    ty_arr_u32_dyn: naga::Handle<naga::Type>,
    ty_arr_atomic_u32_dyn: naga::Handle<naga::Type>,

    // Type lowering cache (AirType TypeId -> Naga Type Handle for non-pointer value types).
    type_cache: HashMap<TypeId, naga::Handle<naga::Type>>,
    naga_size_cache: HashMap<naga::Handle<naga::Type>, (u32, u32)>,

    // Pointer provenance for globals, args, allocas, GEPs, bitcasts, and pointer-typed allocas.
    ptr_bases: HashMap<ValueId, PtrBase>,
    ptr_info: HashMap<ValueId, PtrInfo>,
    ptr_phi_vars: HashMap<ValueId, PtrPhiVar>,
    /// Keyed by `(local_var, const_byte_offset)` (None = dynamic offset slot).
    alloca_stored_ptr_base: HashMap<(naga::Handle<naga::LocalVariable>, Option<u32>), PtrBase>,

    // Function constant Naga expressions (in `naga_fn.expressions` or `module.overrides`).
    fc_overrides: HashMap<u32, naga::Handle<naga::Override>>,

    // Entry point builtin argument handles.
    builtin_args: HashMap<AirBuiltin, naga::Handle<naga::Expression>>,
    arg_values: HashMap<ValueId, naga::Handle<naga::Expression>>,

    // Runtime helper local for materializing non-finite float bitcasts (WebGPU spec compliance).
    nonfinite_tmp_var: Option<naga::Handle<naga::LocalVariable>>,

    // SSA & spill management.
    spill_vars: HashMap<ValueId, naga::Handle<naga::LocalVariable>>,
    /// PHI nodes indexed by target block `to`.
    block_phis: HashMap<BlockId, Vec<PhiBlockEntry>>,
    /// Lexical expression scope stack (for zero-overhead uniform SSA preservation!).
    scope_stack: Vec<HashMap<ValueId, naga::Handle<naga::Expression>>>,
    /// Pointer offset expressions cached per lexical scope.
    ptr_scope_stack: Vec<HashMap<ValueId, PtrInfo>>,

    /// Set of values defined in a block and read in another block (or PHI).
    cross_block_vals: BTreeSet<ValueId>,
    /// Whether we are currently inside a StateMachine (forces spilling & rejects barriers).
    in_state_machine: bool,

    total_alloca_bytes: u32,
    total_workgroup_bytes: u32,
    total_const_global_words: usize,
}

impl<'a> LowerCtx<'a> {
    fn new(
        air: &'a AirModule,
        func: &'a AirFunction,
        arg_meta: &'a [KernelArgMeta],
        fc_map: &'a BTreeMap<ValueId, FuncConstMeta>,
        options: &'a CompileOptions,
    ) -> Result<Self, AirError> {
        let mut module = naga::Module::default();
        let ty_u32 = add_type(&mut module, naga::TypeInner::Scalar(naga::Scalar::U32), None);
        let ty_f32 = add_type(&mut module, naga::TypeInner::Scalar(naga::Scalar::F32), None);
        let ty_bool = add_type(&mut module, naga::TypeInner::Scalar(naga::Scalar::BOOL), None);
        let ty_vec3_u32 = add_type(
            &mut module,
            naga::TypeInner::Vector {
                size: naga::VectorSize::Tri,
                scalar: naga::Scalar::U32,
            },
            None,
        );
        let ty_vec2_f32 = add_type(
            &mut module,
            naga::TypeInner::Vector {
                size: naga::VectorSize::Bi,
                scalar: naga::Scalar::F32,
            },
            None,
        );
        let ty_arr_u32_dyn = add_type(
            &mut module,
            naga::TypeInner::Array {
                base: ty_u32,
                size: naga::ArraySize::Dynamic,
                stride: 4,
            },
            None,
        );
        let ty_atomic_u32 = add_type(&mut module, naga::TypeInner::Atomic(naga::Scalar::U32), None);
        let ty_arr_atomic_u32_dyn = add_type(
            &mut module,
            naga::TypeInner::Array {
                base: ty_atomic_u32,
                size: naga::ArraySize::Dynamic,
                stride: 4,
            },
            None,
        );

        let ep_name = sanitize_ident(&func.name);
        let naga_fn = naga::Function {
            name: Some(ep_name.clone()),
            ..Default::default()
        };

        Ok(Self {
            air,
            func,
            arg_meta,
            fc_map,
            options,
            module,
            naga_fn,
            entry_point_name: ep_name,
            used_capabilities: naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            binding_infos: Vec::new(),
            used_fc_ids: BTreeSet::new(),
            ty_u32,
            ty_f32,
            ty_bool,
            ty_vec3_u32,
            ty_vec2_f32,
            ty_arr_u32_dyn,
            ty_arr_atomic_u32_dyn,
            type_cache: HashMap::new(),
            naga_size_cache: HashMap::new(),
            ptr_bases: HashMap::new(),
            ptr_info: HashMap::new(),
            ptr_phi_vars: HashMap::new(),
            alloca_stored_ptr_base: HashMap::new(),
            fc_overrides: HashMap::new(),
            builtin_args: HashMap::new(),
            arg_values: HashMap::new(),
            nonfinite_tmp_var: None,
            spill_vars: HashMap::new(),
            block_phis: HashMap::new(),
            scope_stack: vec![HashMap::new()],
            ptr_scope_stack: vec![HashMap::new()],
            cross_block_vals: BTreeSet::new(),
            in_state_machine: false,
            total_alloca_bytes: 0,
            total_workgroup_bytes: 0,
            total_const_global_words: 0,
        })
    }

    fn build_module(&mut self) -> Result<(), AirError> {
        // 1. Pre-scan pointer origins to detect which buffers / workgroup vars are written or atomic.
        let (written_roots, atomic_roots) = self.prescan_memory_usage();

        // 2. Declare storage buffers, dynamic threadgroup buffers, and entry-point builtin args.
        self.setup_kernel_args(&written_roots, &atomic_roots)?;

        // 3. Declare module globals (workgroup shared memory, function constants, constant LUTs).
        self.setup_module_globals(&atomic_roots)?;

        // 4. Analyze CFG and build structured control flow tree first so we only
        // allocate spill LocalVariables for values that escape their lexical scope.
        let cfg = CfgInfo::analyze(self.func)?;
        let tree = cfg.structurize(self.func);

        // 5. Collect PHIs, lexical-scope-escaping values, and allocas.
        self.prescan_ssa_and_allocas(&tree)?;

        // 6. Emit Naga statements into entry-point body.
        // Emit entry-point builtin adapters ONCE at the function entry so they dominate
        // all blocks including StateMachine switch cases and block-0 loops!
        let mut body = naga::Block::new();
        self.emit_entry_arg_adapters(&mut body)?;
        self.emit_nodes(&tree, &mut body)?;
        if self.naga_fn.expressions.len() > MAX_NAGA_EXPRS {
            return Err(AirError::Lower(
                "emitted Naga expression budget exceeded".to_string(),
            ));
        }
        self.naga_fn.body = body;

        // 7. Attach entry point to Naga module.
        let ep = naga::EntryPoint {
            name: self.entry_point_name.clone(),
            stage: naga::ShaderStage::Compute,
            early_depth_test: None,
            workgroup_size: self.options.workgroup_size,
            workgroup_size_overrides: None,
            function: std::mem::take(&mut self.naga_fn),
            mesh_info: None,
            task_payload: None,
            incoming_ray_payload: None,
        };
        self.module.entry_points.push(ep);
        Ok(())
    }

    /// Pre-scan which root pointer ValueIds (args / globals) receive stores or atomics.
    fn prescan_memory_usage(&self) -> (BTreeSet<ValueId>, BTreeSet<ValueId>) {
        // Build simple pointer provenance parent map (GEP / BitCast / AddrSpaceCast / PHI).
        let mut parent: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
        for bb in &self.func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::Gep { result, base, .. } => {
                        parent.entry(*result).or_default().push(*base);
                    }
                    AirInst::Cast {
                        result,
                        op: CastOp::BitCast | CastOp::AddrSpaceCast,
                        operand,
                        ..
                    } => {
                        parent.entry(*result).or_default().push(*operand);
                    }
                    AirInst::Phi {
                        result, incoming, ..
                    } => {
                        let e = parent.entry(*result).or_default();
                        for &(v, _) in incoming {
                            e.push(v);
                        }
                    }
                    AirInst::Select {
                        result,
                        true_val,
                        false_val,
                        ..
                    } => {
                        let e = parent.entry(*result).or_default();
                        e.push(*true_val);
                        e.push(*false_val);
                    }
                    _ => {}
                }
            }
        }
        // Also walk module constant GEPs/casts.
        for (vid, v) in self.air.module_values.iter().enumerate() {
            match &v.kind {
                AirValueKind::Const(AirConst::ConstGep { base, .. }) => {
                    parent.entry(vid).or_default().push(*base);
                }
                AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                    parent.entry(vid).or_default().push(*val);
                }
                _ => {}
            }
        }

        // Track stores of pointers into allocas so stores/atomics through loaded pointers are captured.
        let mut alloca_parents: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
        for _ in 0..4 {
            for bb in &self.func.blocks {
                for inst in &bb.insts {
                    if let AirInst::Store { ptr, val, .. } = inst {
                        if let Ok(v) = self.air.resolve_value(self.func, *val) {
                            if matches!(self.air.get_type(v.ty), Ok(AirType::Pointer { .. })) {
                                // Walk `ptr` back to its alloca root.
                                let mut cur = *ptr;
                                let mut seen = BTreeSet::new();
                                while seen.insert(cur) {
                                    if let Some(ps) = parent.get(&cur) {
                                        if let Some(&first) = ps.first() {
                                            cur = first;
                                            continue;
                                        }
                                    }
                                    break;
                                }
                                alloca_parents.entry(cur).or_default().push(*val);
                            }
                        }
                    } else if let AirInst::Load { result, ty, ptr, .. } = inst {
                        if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                            let mut cur = *ptr;
                            let mut seen = BTreeSet::new();
                            while seen.insert(cur) {
                                if let Some(ps) = parent.get(&cur) {
                                    if let Some(&first) = ps.first() {
                                        cur = first;
                                        continue;
                                    }
                                }
                                break;
                            }
                            if let Some(vals) = alloca_parents.get(&cur) {
                                let e = parent.entry(*result).or_default();
                                for &v in vals {
                                    if !e.contains(&v) {
                                        e.push(v);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let find_roots = |start: ValueId| -> Vec<ValueId> {
            let mut roots = Vec::new();
            let mut seen = BTreeSet::new();
            let mut stack = vec![start];
            while let Some(v) = stack.pop() {
                if !seen.insert(v) {
                    continue;
                }
                if let Some(ps) = parent.get(&v) {
                    for &p in ps {
                        stack.push(p);
                    }
                } else {
                    roots.push(v);
                }
            }
            roots
        };

        let mut written = BTreeSet::new();
        let mut atomic = BTreeSet::new();
        for bb in &self.func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::Store { ptr, val, .. } => {
                        let subword = self
                            .air
                            .resolve_value(self.func, *val)
                            .ok()
                            .map(|v| self.type_has_subword_stores(v.ty, 0))
                            .unwrap_or(false);
                        for r in find_roots(*ptr) {
                            written.insert(r);
                            if subword {
                                atomic.insert(r);
                            }
                        }
                    }
                    AirInst::AtomicRmw { ptr, .. } => {
                        for r in find_roots(*ptr) {
                            written.insert(r);
                            atomic.insert(r);
                        }
                    }
                    AirInst::Call { callee, args, .. } => {
                        if let Some(cname) = self.callee_name(*callee) {
                            if (cname.starts_with("llvm.memset")
                                || cname.starts_with("llvm.memcpy")
                                || cname.starts_with("llvm.memmove")
                                || cname.starts_with("air.atomic."))
                                && !args.is_empty()
                            {
                                for r in find_roots(args[0]) {
                                    written.insert(r);
                                    atomic.insert(r);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        (written, atomic)
    }

    fn type_has_subword_stores(&self, ty_id: TypeId, depth: u32) -> bool {
        if depth > MAX_RECURSION_DEPTH {
            return false;
        }
        match self.air.get_type(ty_id) {
            Ok(AirType::Int(bits)) => *bits <= 16,
            Ok(AirType::Half | AirType::BFloat) => true,
            Ok(AirType::Vector { elem, len }) => {
                // `<2 x half>` at 4-byte alignment uses a single 32-bit word store,
                // while odd lengths or unaligned vectors may fall back to sub-word stores.
                if *len == 2 && matches!(self.air.get_type(*elem), Ok(AirType::Half)) {
                    false
                } else {
                    self.type_has_subword_stores(*elem, depth + 1)
                }
            }
            Ok(AirType::Array { elem, .. }) => self.type_has_subword_stores(*elem, depth + 1),
            Ok(AirType::Struct { fields, packed, .. }) => {
                *packed
                    || fields
                        .iter()
                        .any(|&f| self.type_has_subword_stores(f, depth + 1))
            }
            _ => false,
        }
    }

    fn setup_kernel_args(
        &mut self,
        written_roots: &BTreeSet<ValueId>,
        atomic_roots: &BTreeSet<ValueId>,
    ) -> Result<(), AirError> {
        let mut used_slots: BTreeSet<u32> = BTreeSet::new();
        let mut dyn_wg_counter = 0u32;

        for (i, meta) in self.arg_meta.iter().enumerate() {
            let arg_val_id = self.func.arg_value_base + i;
            let param_ty = self.func.param_tys[i];

            if meta.is_buffer {
                if meta.addr_space == 3 {
                    // Dynamic threadgroup shared memory pointer parameter.
                    let bytes = self
                        .options
                        .dynamic_threadgroup_bytes
                        .clamp(4, MAX_WORKGROUP_BYTES);
                    self.total_workgroup_bytes = self
                        .total_workgroup_bytes
                        .checked_add(bytes)
                        .ok_or_else(|| AirError::Lower("total workgroup size overflow".to_string()))?;
                    if self.total_workgroup_bytes > MAX_WORKGROUP_BYTES {
                        return Err(AirError::Lower(format!(
                            "total workgroup memory {} exceeds {MAX_WORKGROUP_BYTES} bytes",
                            self.total_workgroup_bytes
                        )));
                    }
                    let words = bytes.div_ceil(4).max(1);
                    let is_atomic = atomic_roots.contains(&arg_val_id);
                    let elem_ty = if is_atomic {
                        add_type(
                            &mut self.module,
                            naga::TypeInner::Atomic(naga::Scalar::U32),
                            None,
                        )
                    } else {
                        self.ty_u32
                    };
                    let arr_ty = add_type(
                        &mut self.module,
                        naga::TypeInner::Array {
                            base: elem_ty,
                            size: naga::ArraySize::Constant(
                                NonZeroU32::new(words).expect("non-zero"),
                            ),
                            stride: 4,
                        },
                        None,
                    );
                    let gv = self.module.global_variables.append(
                        naga::GlobalVariable {
                            name: Some(format!("tg_dyn_{dyn_wg_counter}")),
                            space: naga::AddressSpace::WorkGroup,
                            binding: None,
                            ty: arr_ty,
                            init: None,
                            memory_decorations: naga::MemoryDecorations::empty(),
                        },
                        naga::Span::UNDEFINED,
                    );
                    dyn_wg_counter += 1;
                    let base = PtrBase::Workgroup {
                        global: gv,
                        atomic: is_atomic,
                    };
                    self.ptr_bases.insert(arg_val_id, base);
                    self.ptr_info.insert(
                        arg_val_id,
                        PtrInfo {
                            base,
                            offset: ByteOffset::Const(0),
                        },
                    );
                } else {
                    // Storage buffer (addrspace 1 = device, addrspace 2 = constant).
                    if !used_slots.insert(meta.slot) {
                        return Err(AirError::Lower(format!(
                            "duplicate buffer binding slot {}",
                            meta.slot
                        )));
                    }
                    let is_atomic = atomic_roots.contains(&arg_val_id);
                    let is_written = written_roots.contains(&arg_val_id);
                    // Read-only storage buffers (`var<storage, read>`) are uniform in WGSL!
                    let read_only =
                        !is_atomic && !is_written && (meta.addr_space == 2 || !meta.is_writable);
                    let access = if read_only {
                        naga::StorageAccess::LOAD
                    } else {
                        naga::StorageAccess::LOAD | naga::StorageAccess::STORE
                    };
                    let arr_ty = if is_atomic {
                        self.ty_arr_atomic_u32_dyn
                    } else {
                        self.ty_arr_u32_dyn
                    };
                    let gv = self.module.global_variables.append(
                        naga::GlobalVariable {
                            name: Some(format!("buf_{}", meta.slot)),
                            space: naga::AddressSpace::Storage { access },
                            binding: Some(naga::ResourceBinding {
                                group: self.options.bind_group,
                                binding: meta.slot,
                            }),
                            ty: arr_ty,
                            init: None,
                            memory_decorations: naga::MemoryDecorations::empty(),
                        },
                        naga::Span::UNDEFINED,
                    );
                    self.binding_infos.push(BufferBindingInfo {
                        group: self.options.bind_group,
                        binding: meta.slot,
                        read_only,
                        atomic: is_atomic,
                    });
                    let base = PtrBase::Storage {
                        global: gv,
                        atomic: is_atomic,
                        read_only,
                    };
                    self.ptr_bases.insert(arg_val_id, base);
                    self.ptr_info.insert(
                        arg_val_id,
                        PtrInfo {
                            base,
                            offset: ByteOffset::Const(0),
                        },
                    );
                }
            } else if let Some(builtin) = meta.builtin {
                let expr = self.get_or_add_builtin(builtin, param_ty)?;
                self.arg_values.insert(arg_val_id, expr);
                self.scope_stack[0].insert(arg_val_id, expr);
            } else {
                // Non-buffer, non-builtin arg (e.g., scalar passed directly): default to zero.
                let nty = self.lower_value_type(param_ty)?;
                let z = self.add_pre_emit(naga::Expression::ZeroValue(nty));
                self.arg_values.insert(arg_val_id, z);
                self.scope_stack[0].insert(arg_val_id, z);
            }
        }
        Ok(())
    }

    fn get_or_add_builtin(
        &mut self,
        builtin: AirBuiltin,
        param_ty: TypeId,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let base_expr = match builtin {
            AirBuiltin::WorkgroupSize => {
                // WGSL does not have `@builtin(workgroup_size)`; synthesize from compile options!
                let gx = self.module.global_expressions.append(
                    naga::Expression::Literal(naga::Literal::U32(self.options.workgroup_size[0])),
                    naga::Span::UNDEFINED,
                );
                let gy = self.module.global_expressions.append(
                    naga::Expression::Literal(naga::Literal::U32(self.options.workgroup_size[1])),
                    naga::Span::UNDEFINED,
                );
                let gz = self.module.global_expressions.append(
                    naga::Expression::Literal(naga::Literal::U32(self.options.workgroup_size[2])),
                    naga::Span::UNDEFINED,
                );
                let gvec = self.module.global_expressions.append(
                    naga::Expression::Compose {
                        ty: self.ty_vec3_u32,
                        components: vec![gx, gy, gz],
                    },
                    naga::Span::UNDEFINED,
                );
                let c = self.module.constants.append(
                    naga::Constant {
                        name: Some("workgroup_size_val".to_string()),
                        ty: self.ty_vec3_u32,
                        init: gvec,
                    },
                    naga::Span::UNDEFINED,
                );
                self.add_pre_emit(naga::Expression::Constant(c))
            }
            AirBuiltin::GridSize => {
                // Synthesize `num_workgroups * workgroup_size` via `@builtin(num_workgroups)` later;
                // store the `@builtin(num_workgroups)` handle here and scale at entry.
                self.ensure_naga_builtin_arg(AirBuiltin::NumWorkgroups)?
            }
            other => self.ensure_naga_builtin_arg(other)?,
        };

        // Match parameter width (`i32` -> `.x`, `<2 x i32>` -> `.xy`, `<3 x i32>` -> full vec3).
        let base_is_vec3 = !matches!(
            builtin,
            AirBuiltin::LocalInvocationIndex
                | AirBuiltin::SubgroupLocalInvocationId
                | AirBuiltin::SubgroupSize
                | AirBuiltin::SubgroupId
                | AirBuiltin::NumSubgroups
        );
        if builtin == AirBuiltin::GridSize {
            // We'll multiply by workgroup_size at entry of block 0, for now return
            // a marker or compute right here in a tiny entry init!
            // Actually, remember: any non-pre-emit expression must be emitted inside `body`.
            // Let's handle GridSize scaling when `GridSize` is accessed or at entry of `emit_nodes`.
            let _ = base_is_vec3;
            return Ok(base_expr);
        }
        let _ = param_ty;
        Ok(base_expr)
    }

    fn ensure_naga_builtin_arg(
        &mut self,
        builtin: AirBuiltin,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let Some(&h) = self.builtin_args.get(&builtin) {
            return Ok(h);
        }
        let (nb, ty, name) = match builtin {
            AirBuiltin::GlobalInvocationId => (
                naga::BuiltIn::GlobalInvocationId,
                self.ty_vec3_u32,
                "global_id",
            ),
            AirBuiltin::LocalInvocationId => (
                naga::BuiltIn::LocalInvocationId,
                self.ty_vec3_u32,
                "local_id",
            ),
            AirBuiltin::WorkgroupId => (naga::BuiltIn::WorkGroupId, self.ty_vec3_u32, "group_id"),
            AirBuiltin::NumWorkgroups => (
                naga::BuiltIn::NumWorkGroups,
                self.ty_vec3_u32,
                "num_groups",
            ),
            AirBuiltin::LocalInvocationIndex => (
                naga::BuiltIn::LocalInvocationIndex,
                self.ty_u32,
                "local_idx",
            ),
            AirBuiltin::SubgroupLocalInvocationId => {
                self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
                (
                    naga::BuiltIn::SubgroupInvocationId,
                    self.ty_u32,
                    "sg_lane_id",
                )
            }
            AirBuiltin::SubgroupSize => {
                self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
                (naga::BuiltIn::SubgroupSize, self.ty_u32, "sg_size")
            }
            AirBuiltin::SubgroupId => {
                self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
                (naga::BuiltIn::SubgroupId, self.ty_u32, "sg_id")
            }
            AirBuiltin::NumSubgroups => {
                self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
                (naga::BuiltIn::NumSubgroups, self.ty_u32, "num_sgs")
            }
            AirBuiltin::WorkgroupSize | AirBuiltin::GridSize => {
                return Err(AirError::Lower("internal builtin dispatch error".to_string()));
            }
        };

        let arg_idx = self.naga_fn.arguments.len() as u32;
        self.naga_fn.arguments.push(naga::FunctionArgument {
            name: Some(name.to_string()),
            ty,
            binding: Some(naga::Binding::BuiltIn(nb)),
        });
        let expr = self.add_pre_emit(naga::Expression::FunctionArgument(arg_idx));
        self.builtin_args.insert(builtin, expr);
        Ok(expr)
    }

    fn setup_module_globals(
        &mut self,
        atomic_roots: &BTreeSet<ValueId>,
    ) -> Result<(), AirError> {
        // Collect global ValueIds actually referenced by the kernel function so we don't emit
        // unused threadgroup arrays from other kernels in the same .metallib!
        let referenced = self.collect_referenced_module_values();

        // Register function constant globals first.
        for (&gv_id, fc) in self.fc_map {
            if !referenced.contains(&gv_id) {
                continue;
            }
            self.used_fc_ids.insert(fc.spec_id);
            let base = PtrBase::FuncConst(fc.spec_id);
            self.ptr_bases.insert(gv_id, base);
            self.ptr_info.insert(
                gv_id,
                PtrInfo {
                    base,
                    offset: ByteOffset::Const(0),
                },
            );

            // If caller requested WGSL `@id(N) override` for unspecified constants, declare it.
            if self.options.emit_overrides_for_unspecified
                && !self.options.function_constants.contains_key(&fc.spec_id)
                && !self.fc_overrides.contains_key(&fc.spec_id)
            {
                let (ov_ty, init_lit) = if fc.is_air_bool {
                    (self.ty_bool, naga::Literal::Bool(false))
                } else {
                    match self.air.get_type(fc.value_ty)? {
                        AirType::Int(1) => (self.ty_bool, naga::Literal::Bool(false)),
                        AirType::Float | AirType::Half => (self.ty_f32, naga::Literal::F32(0.0)),
                        _ => (self.ty_u32, naga::Literal::U32(0)),
                    }
                };
                let init_expr = self
                    .module
                    .global_expressions
                    .append(naga::Expression::Literal(init_lit), naga::Span::UNDEFINED);
                let ov = self.module.overrides.append(
                    naga::Override {
                        name: Some(format!("fc_{}", fc.spec_id)),
                        id: Some(fc.spec_id as u16),
                        ty: ov_ty,
                        init: Some(init_expr),
                    },
                    naga::Span::UNDEFINED,
                );
                self.fc_overrides.insert(fc.spec_id, ov);
            }
        }

        // Declare referenced threadgroup (`addr_space == 3`) and constant LUT globals.
        for (gi, gv) in self.air.globals.iter().enumerate() {
            if !referenced.contains(&gv.value_id) {
                continue;
            }
            if self.ptr_bases.contains_key(&gv.value_id) {
                continue;
            }
            if gv.addr_space == 3 {
                let (sz, _) = self.air.type_layout(gv.value_ty, 0)?;
                self.total_workgroup_bytes = self
                    .total_workgroup_bytes
                    .checked_add(sz)
                    .ok_or_else(|| AirError::Lower("total workgroup size overflow".to_string()))?;
                if self.total_workgroup_bytes > MAX_WORKGROUP_BYTES {
                    return Err(AirError::Lower(format!(
                        "threadgroup global '{}' pushes total workgroup memory past {MAX_WORKGROUP_BYTES} bytes",
                        gv.name
                    )));
                }
                let words = sz.div_ceil(4).max(1);
                let is_atomic = atomic_roots.contains(&gv.value_id);
                let elem_ty = if is_atomic {
                    add_type(
                        &mut self.module,
                        naga::TypeInner::Atomic(naga::Scalar::U32),
                        None,
                    )
                } else {
                    self.ty_u32
                };
                let arr_ty = add_type(
                    &mut self.module,
                    naga::TypeInner::Array {
                        base: elem_ty,
                        size: naga::ArraySize::Constant(
                            NonZeroU32::new(words).expect("non-zero"),
                        ),
                        stride: 4,
                    },
                    None,
                );
                let handle = self.module.global_variables.append(
                    naga::GlobalVariable {
                        name: Some(format!("tg_{gi}")),
                        space: naga::AddressSpace::WorkGroup,
                        binding: None,
                        ty: arr_ty,
                        init: None,
                        memory_decorations: naga::MemoryDecorations::empty(),
                    },
                    naga::Span::UNDEFINED,
                );
                let base = PtrBase::Workgroup {
                    global: handle,
                    atomic: is_atomic,
                };
                self.ptr_bases.insert(gv.value_id, base);
                self.ptr_info.insert(
                    gv.value_id,
                    PtrInfo {
                        base,
                        offset: ByteOffset::Const(0),
                    },
                );
            } else if let Some(init_id) = gv.init_val {
                // Constant lookup table in module (serialize initializer to u32 words).
                let (sz, _) = self.air.type_layout(gv.value_ty, 0)?;
                if sz > MAX_ALLOCA_BYTES {
                    return Err(AirError::Lower(format!(
                        "constant global '{}' size {sz} exceeds {MAX_ALLOCA_BYTES} bytes",
                        gv.name
                    )));
                }
                let word_count_est = sz.div_ceil(4).max(1) as usize;
                self.total_const_global_words = self
                    .total_const_global_words
                    .saturating_add(word_count_est);
                if self.total_const_global_words > MAX_TOTAL_CONST_GLOBAL_WORDS {
                    return Err(AirError::Lower(
                        "cumulative constant global word budget exceeded".to_string(),
                    ));
                }
                let mut bytes = vec![0u8; sz.max(4) as usize];
                self.serialize_const_bytes(init_id, gv.value_ty, &mut bytes, 0, 0)?;
                let words: Vec<u32> = bytes
                    .chunks(4)
                    .map(|c| {
                        let mut b = [0u8; 4];
                        b[..c.len()].copy_from_slice(c);
                        u32::from_le_bytes(b)
                    })
                    .collect();
                let word_count = words.len() as u32;
                let arr_ty = add_type(
                    &mut self.module,
                    naga::TypeInner::Array {
                        base: self.ty_u32,
                        size: naga::ArraySize::Constant(
                            NonZeroU32::new(word_count).expect("non-zero"),
                        ),
                        stride: 4,
                    },
                    None,
                );
                let mut comps = Vec::with_capacity(words.len());
                for w in words {
                    comps.push(self.module.global_expressions.append(
                        naga::Expression::Literal(naga::Literal::U32(w)),
                        naga::Span::UNDEFINED,
                    ));
                }
                let init_expr = self.module.global_expressions.append(
                    naga::Expression::Compose {
                        ty: arr_ty,
                        components: comps,
                    },
                    naga::Span::UNDEFINED,
                );
                let handle = self.module.global_variables.append(
                    naga::GlobalVariable {
                        name: Some(format!("cg_{gi}")),
                        space: naga::AddressSpace::Private,
                        binding: None,
                        ty: arr_ty,
                        init: Some(init_expr),
                        memory_decorations: naga::MemoryDecorations::empty(),
                    },
                    naga::Span::UNDEFINED,
                );
                let base = PtrBase::PrivateConst { global: handle };
                self.ptr_bases.insert(gv.value_id, base);
                self.ptr_info.insert(
                    gv.value_id,
                    PtrInfo {
                        base,
                        offset: ByteOffset::Const(0),
                    },
                );
            }
        }
        Ok(())
    }

    fn collect_referenced_module_values(&self) -> BTreeSet<ValueId> {
        let mut refs = BTreeSet::new();
        let mut work = Vec::new();
        let mut push_val = |v: ValueId| {
            if v < self.air.module_values.len() && refs.insert(v) {
                work.push(v);
            }
        };
        for bb in &self.func.blocks {
            for inst in &bb.insts {
                for_each_inst_operand(inst, &mut push_val);
            }
        }
        while let Some(v) = work.pop() {
            match &self.air.module_values[v].kind {
                AirValueKind::Const(AirConst::Aggregate(items)) => {
                    for &x in items {
                        if x < self.air.module_values.len() && refs.insert(x) {
                            work.push(x);
                        }
                    }
                }
                AirValueKind::Const(AirConst::ConstGep { base, indices, .. }) => {
                    if *base < self.air.module_values.len() && refs.insert(*base) {
                        work.push(*base);
                    }
                    for &idx in indices {
                        if idx < self.air.module_values.len() && refs.insert(idx) {
                            work.push(idx);
                        }
                    }
                }
                AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                    if *val < self.air.module_values.len() && refs.insert(*val) {
                        work.push(*val);
                    }
                }
                AirValueKind::Const(AirConst::ConstBinOp { lhs, rhs, .. }) => {
                    if *lhs < self.air.module_values.len() && refs.insert(*lhs) {
                        work.push(*lhs);
                    }
                    if *rhs < self.air.module_values.len() && refs.insert(*rhs) {
                        work.push(*rhs);
                    }
                }
                _ => {}
            }
        }
        refs
    }

    fn serialize_const_bytes(
        &self,
        val_id: ValueId,
        ty_id: TypeId,
        buf: &mut [u8],
        offset: usize,
        depth: u32,
    ) -> Result<(), AirError> {
        if depth > 24 {
            return Err(AirError::Lower("constant initializer too deep".to_string()));
        }
        let val = self
            .air
            .module_values
            .get(val_id)
            .ok_or_else(|| AirError::Lower("constant init value out of range".to_string()))?;
        match &val.kind {
            AirValueKind::Const(AirConst::Null | AirConst::Undef | AirConst::Poison) => Ok(()),
            AirValueKind::Const(AirConst::Int(n)) => {
                let (sz, _) = self.air.type_layout(ty_id, 0)?;
                let raw = n.to_le_bytes();
                let copy_len = (sz as usize).min(8);
                if offset + copy_len <= buf.len() {
                    buf[offset..offset + copy_len].copy_from_slice(&raw[..copy_len]);
                }
                Ok(())
            }
            AirValueKind::Const(AirConst::Float16(bits)) => {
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
                let (elem_ty, max_len) = match self.air.get_type(ty_id)? {
                    AirType::Array { elem, len } => (*elem, *len as usize),
                    AirType::Vector { elem, len } => (*elem, *len as usize),
                    _ => return Ok(()),
                };
                let (es, _) = self.air.type_layout(elem_ty, 0)?;
                let es_u = es as usize;
                let is_double = matches!(self.air.get_type(elem_ty)?, AirType::Double);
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
            AirValueKind::Const(AirConst::Aggregate(items)) => match self.air.get_type(ty_id)? {
                AirType::Array { elem, len } => {
                    let (es, _) = self.air.type_layout(*elem, 0)?;
                    let es_u = es as usize;
                    for (i, &item_id) in items.iter().take(*len as usize).enumerate() {
                        let rel = i
                            .checked_mul(es_u)
                            .and_then(|r| offset.checked_add(r))
                            .ok_or_else(|| {
                                AirError::Lower("const aggregate offset overflow".to_string())
                            })?;
                        self.serialize_const_bytes(item_id, *elem, buf, rel, depth + 1)?;
                    }
                    Ok(())
                }
                AirType::Vector { elem, len } => {
                    let (es, _) = self.air.type_layout(*elem, 0)?;
                    let es_u = es as usize;
                    for (i, &item_id) in items.iter().take(*len as usize).enumerate() {
                        let rel = i
                            .checked_mul(es_u)
                            .and_then(|r| offset.checked_add(r))
                            .ok_or_else(|| {
                                AirError::Lower("const aggregate offset overflow".to_string())
                            })?;
                        self.serialize_const_bytes(item_id, *elem, buf, rel, depth + 1)?;
                    }
                    Ok(())
                }
                AirType::Struct { .. } => {
                    let foffs = self.air.struct_field_offsets(ty_id)?;
                    for (&item_id, &(foff, fty)) in items.iter().zip(foffs.iter()) {
                        let rel = offset.checked_add(foff as usize).ok_or_else(|| {
                            AirError::Lower("const struct offset overflow".to_string())
                        })?;
                        self.serialize_const_bytes(item_id, fty, buf, rel, depth + 1)?;
                    }
                    Ok(())
                }
                _ => Ok(()),
            },
            _ => Ok(()),
        }
    }

    /// Pre-scan PHIs, cross-block SSA values, and `alloca` instructions so every
    /// `LocalVariable` is registered in `naga_fn.local_variables` before codegen.
    fn prescan_ssa_and_allocas(&mut self, tree: &[StructuredNode]) -> Result<(), AirError> {
        let mut def_block: HashMap<ValueId, BlockId> = HashMap::new();
        let mut def_ty: HashMap<ValueId, TypeId> = HashMap::new();

        for (bi, bb) in self.func.blocks.iter().enumerate() {
            for inst in &bb.insts {
                if let Some(res) = inst.result_id() {
                    def_block.insert(res, bi);
                    if let Ok(v) = self.air.resolve_value(self.func, res) {
                        def_ty.insert(res, v.ty);
                    }
                }
                match inst {
                    AirInst::Alloca {
                        result,
                        alloc_ty,
                        count,
                        ..
                    } => {
                        let cnt = self.const_u32(*count).ok_or_else(|| {
                            AirError::Lower("dynamic-size alloca is unsupported".to_string())
                        })?;
                        let cnt = cnt.max(1);
                        let (elem_sz, _) = self.air.type_layout(*alloc_ty, 0)?;
                        let bytes = elem_sz
                            .checked_mul(cnt)
                            .ok_or_else(|| AirError::Lower("alloca size overflow".to_string()))?;
                        if bytes > MAX_ALLOCA_BYTES {
                            return Err(AirError::Lower(format!(
                                "alloca size {bytes} exceeds {MAX_ALLOCA_BYTES} bytes"
                            )));
                        }
                        self.total_alloca_bytes = self
                            .total_alloca_bytes
                            .checked_add(bytes)
                            .ok_or_else(|| AirError::Lower("total alloca overflow".to_string()))?;
                        if self.total_alloca_bytes > MAX_TOTAL_ALLOCA_BYTES {
                            return Err(AirError::Lower(
                                "total alloca stack size exceeds 64 KiB".to_string(),
                            ));
                        }
                        let words = bytes.div_ceil(4).max(1);
                        let arr_ty = add_type(
                            &mut self.module,
                            naga::TypeInner::Array {
                                base: self.ty_u32,
                                size: naga::ArraySize::Constant(
                                    NonZeroU32::new(words).expect("non-zero"),
                                ),
                                stride: 4,
                            },
                            None,
                        );
                        let lv = self.naga_fn.local_variables.append(
                            naga::LocalVariable {
                                name: Some(format!("alloca_{result}")),
                                ty: arr_ty,
                                init: None,
                            },
                            naga::Span::UNDEFINED,
                        );
                        let base = PtrBase::Local { local: lv };
                        self.ptr_bases.insert(*result, base);
                        self.ptr_info.insert(
                            *result,
                            PtrInfo {
                                base,
                                offset: ByteOffset::Const(0),
                            },
                        );
                    }
                    AirInst::Phi {
                        result,
                        ty,
                        incoming,
                    } => {
                        self.block_phis
                            .entry(bi)
                            .or_default()
                            .push((*result, *ty, incoming.clone()));
                        self.cross_block_vals.insert(*result);
                    }
                    _ => {}
                }
            }
        }

        // Propagate pointer bases through module ConstGep/ConstCast, GEP, BitCast,
        // AddrSpaceCast, Pointer PHIs, Select, and Store+Load through alloca (`LocalVariable`).
        let mut const_gep_off: HashMap<ValueId, Option<u32>> = HashMap::new();
        for (&vid, pinfo) in &self.ptr_info {
            if let ByteOffset::Const(c) = pinfo.offset {
                const_gep_off.insert(vid, Some(c));
            }
        }
        let max_prop_iters = (self.func.blocks.len() * 4).clamp(16, 256);
        for _ in 0..max_prop_iters {
            let mut changed = false;
            // Propagate through module-level ConstGep / ConstCast (common for `@tg_shared` arrays).
            for (vid, v) in self.air.module_values.iter().enumerate() {
                if self.ptr_bases.contains_key(&vid) {
                    continue;
                }
                match &v.kind {
                    AirValueKind::Const(AirConst::ConstGep { base, .. }) => {
                        if let Some(&b) = self.ptr_bases.get(base) {
                            self.ptr_bases.insert(vid, b);
                            changed = true;
                        }
                    }
                    AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                        if let Some(&b) = self.ptr_bases.get(val) {
                            self.ptr_bases.insert(vid, b);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
            for bb in &self.func.blocks {
                for inst in &bb.insts {
                    match inst {
                        AirInst::Gep {
                            result,
                            source_elem_ty,
                            base,
                            indices,
                            ..
                        } => {
                            if !self.ptr_bases.contains_key(result) {
                                if let Some(&b) = self.ptr_bases.get(base) {
                                    self.ptr_bases.insert(*result, b);
                                    changed = true;
                                }
                            }
                            if !const_gep_off.contains_key(result) {
                                if let Some(Some(base_off)) = const_gep_off.get(base).copied() {
                                    if let Some(delta) =
                                        self.try_const_gep_delta(*base, *source_elem_ty, indices)
                                    {
                                        const_gep_off
                                            .insert(*result, Some(base_off.wrapping_add(delta)));
                                    } else {
                                        const_gep_off.insert(*result, None);
                                    }
                                }
                            }
                        }
                        AirInst::Cast {
                            result,
                            op: CastOp::BitCast | CastOp::AddrSpaceCast,
                            operand,
                            ..
                        } => {
                            if !self.ptr_bases.contains_key(result) {
                                if let Some(&b) = self.ptr_bases.get(operand) {
                                    self.ptr_bases.insert(*result, b);
                                    changed = true;
                                }
                            }
                            if !const_gep_off.contains_key(result) {
                                if let Some(&off) = const_gep_off.get(operand) {
                                    const_gep_off.insert(*result, off);
                                }
                            }
                        }
                        AirInst::Select {
                            result,
                            ty,
                            true_val,
                            false_val,
                            ..
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                            if !self.ptr_bases.contains_key(result) {
                                if let Some(&b) = self
                                    .ptr_bases
                                    .get(true_val)
                                    .or_else(|| self.ptr_bases.get(false_val))
                                {
                                    self.ptr_bases.insert(*result, b);
                                    changed = true;
                                }
                            }
                        }
                        AirInst::Store { ptr, val, .. } => {
                            if let (Some(&PtrBase::Local { local }), Some(&stored_base)) =
                                (self.ptr_bases.get(ptr), self.ptr_bases.get(val))
                            {
                                if stored_base != PtrBase::Null {
                                    let slot_off = const_gep_off.get(ptr).copied().flatten();
                                    let key = (local, slot_off);
                                    if let Some(&prev) = self.alloca_stored_ptr_base.get(&key) {
                                        if prev != stored_base {
                                            return Err(AirError::Lower(
                                                "conflicting pointer bases stored into same alloca slot"
                                                    .to_string(),
                                            ));
                                        }
                                    } else {
                                        self.alloca_stored_ptr_base.insert(key, stored_base);
                                        changed = true;
                                    }
                                    // Also record dynamic-slot fallback if all stores to this alloca agree.
                                    let dyn_key = (local, None);
                                    self.alloca_stored_ptr_base
                                        .entry(dyn_key)
                                        .or_insert(stored_base);
                                }
                            }
                        }
                        AirInst::Load {
                            result, ty, ptr, ..
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                            if !self.ptr_bases.contains_key(result) {
                                if let Some(&PtrBase::Local { local }) = self.ptr_bases.get(ptr) {
                                    let slot_off = const_gep_off.get(ptr).copied().flatten();
                                    let loaded_base = self
                                        .alloca_stored_ptr_base
                                        .get(&(local, slot_off))
                                        .or_else(|| self.alloca_stored_ptr_base.get(&(local, None)))
                                        .copied();
                                    if let Some(b) = loaded_base {
                                        self.ptr_bases.insert(*result, b);
                                        changed = true;
                                    }
                                }
                            }
                        }
                        AirInst::Phi {
                            result,
                            ty,
                            incoming,
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                            let mut agreed: Option<PtrBase> = None;
                            for &(v, _) in incoming {
                                if let Some(&b) = self.ptr_bases.get(&v) {
                                    if b == PtrBase::Null {
                                        continue;
                                    }
                                    if let Some(prev) = agreed {
                                        if prev != b {
                                            return Err(AirError::Lower(
                                                "pointer PHI merges pointers from different buffers/spaces"
                                                    .to_string(),
                                            ));
                                        }
                                    } else {
                                        agreed = Some(b);
                                    }
                                }
                            }
                            if let Some(b) = agreed {
                                if !self.ptr_bases.contains_key(result) {
                                    self.ptr_bases.insert(*result, b);
                                    changed = true;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // Identify values that escape their lexical StructuredNode scope (or cross StateMachine
        // blocks) so we only allocate LocalVariable spill slots where actually read across scopes.
        let mut scope_defs: Vec<BTreeSet<ValueId>> = vec![BTreeSet::new()];
        self.collect_needed_spills(tree, &def_block, &mut scope_defs);

        // Allocate `LocalVariable` slots for PHIs and cross-block non-pointer values.
        let mut all_phis: BTreeSet<ValueId> = BTreeSet::new();
        let phi_items: Vec<(ValueId, TypeId)> = self
            .block_phis
            .values()
            .flat_map(|v| v.iter().map(|&(res, ty, _)| (res, ty)))
            .collect();
        for (res, ty) in phi_items {
            all_phis.insert(res);
            if matches!(self.air.get_type(ty), Ok(AirType::Pointer { .. })) {
                let base = self.ptr_bases.get(&res).copied().unwrap_or(PtrBase::Null);
                let lv = self.naga_fn.local_variables.append(
                    naga::LocalVariable {
                        name: Some(format!("ptr_phi_{res}")),
                        ty: self.ty_u32,
                        init: None,
                    },
                    naga::Span::UNDEFINED,
                );
                self.ptr_phi_vars.insert(
                    res,
                    PtrPhiVar {
                        base,
                        offset_var: lv,
                    },
                );
            } else {
                let nty = self.lower_value_type(ty)?;
                let lv = self.naga_fn.local_variables.append(
                    naga::LocalVariable {
                        name: Some(format!("phi_{res}")),
                        ty: nty,
                        init: None,
                    },
                    naga::Span::UNDEFINED,
                );
                self.spill_vars.insert(res, lv);
            }
        }

        let cross_vids: Vec<ValueId> = self.cross_block_vals.iter().copied().collect();
        for vid in cross_vids {
            if all_phis.contains(&vid) || self.spill_vars.contains_key(&vid) {
                continue;
            }
            let Some(&ty_id) = def_ty.get(&vid) else {
                continue;
            };
            if matches!(
                self.air.get_type(ty_id),
                Ok(AirType::Void | AirType::Label | AirType::Metadata | AirType::Opaque)
            ) {
                continue;
            }
            if matches!(self.air.get_type(ty_id), Ok(AirType::Pointer { .. })) {
                if let Some(&base) = self.ptr_bases.get(&vid) {
                    let lv = self.naga_fn.local_variables.append(
                        naga::LocalVariable {
                            name: Some(format!("ptr_v_{vid}")),
                            ty: self.ty_u32,
                            init: None,
                        },
                        naga::Span::UNDEFINED,
                    );
                    self.ptr_phi_vars.insert(
                        vid,
                        PtrPhiVar {
                            base,
                            offset_var: lv,
                        },
                    );
                }
                continue;
            }
            let nty = self.lower_value_type(ty_id)?;
            let lv = self.naga_fn.local_variables.append(
                naga::LocalVariable {
                    name: Some(format!("v_{vid}")),
                    ty: nty,
                    init: None,
                },
                naga::Span::UNDEFINED,
            );
            self.spill_vars.insert(vid, lv);
        }

        Ok(())
    }

    fn collect_needed_spills(
        &mut self,
        nodes: &[StructuredNode],
        def_block: &HashMap<ValueId, BlockId>,
        scopes: &mut Vec<BTreeSet<ValueId>>,
    ) {
        let is_in_scope = |v: ValueId, scopes: &[BTreeSet<ValueId>]| -> bool {
            scopes.iter().rev().any(|s| s.contains(&v))
        };
        for node in nodes {
            match node {
                StructuredNode::BasicBlock(bi) => {
                    for inst in &self.func.blocks[*bi].insts {
                        if let AirInst::Phi { result, .. } = inst {
                            if let Some(top) = scopes.last_mut() {
                                top.insert(*result);
                            }
                            continue;
                        }
                        for_each_inst_operand(inst, &mut |v| {
                            if def_block.contains_key(&v) && !is_in_scope(v, scopes) {
                                self.cross_block_vals.insert(v);
                            }
                        });
                        if let Some(res) = inst.result_id() {
                            if let Some(top) = scopes.last_mut() {
                                top.insert(res);
                            }
                        }
                    }
                }
                StructuredNode::PhiEdge { from, to } => {
                    if let Some(phis) = self.block_phis.get(to) {
                        for (_, _, incoming) in phis {
                            for &(v, inc_from) in incoming {
                                if inc_from == *from
                                    && def_block.contains_key(&v)
                                    && !is_in_scope(v, scopes)
                                {
                                    self.cross_block_vals.insert(v);
                                }
                            }
                        }
                    }
                }
                StructuredNode::If {
                    cond_val,
                    then_body,
                    else_body,
                } => {
                    if def_block.contains_key(cond_val) && !is_in_scope(*cond_val, scopes) {
                        self.cross_block_vals.insert(*cond_val);
                    }
                    scopes.push(BTreeSet::new());
                    self.collect_needed_spills(then_body, def_block, scopes);
                    scopes.pop();
                    scopes.push(BTreeSet::new());
                    self.collect_needed_spills(else_body, def_block, scopes);
                    scopes.pop();
                }
                StructuredNode::Switch {
                    cond_val,
                    cases,
                    default_body,
                } => {
                    if def_block.contains_key(cond_val) && !is_in_scope(*cond_val, scopes) {
                        self.cross_block_vals.insert(*cond_val);
                    }
                    for (_, body) in cases {
                        scopes.push(BTreeSet::new());
                        self.collect_needed_spills(body, def_block, scopes);
                        scopes.pop();
                    }
                    scopes.push(BTreeSet::new());
                    self.collect_needed_spills(default_body, def_block, scopes);
                    scopes.pop();
                }
                StructuredNode::Loop { body, .. } => {
                    scopes.push(BTreeSet::new());
                    self.collect_needed_spills(body, def_block, scopes);
                    scopes.pop();
                }
                StructuredNode::StateMachine { blocks, .. } => {
                    // Inside a state machine each block executes in an isolated switch arm, so
                    // any cross-block value used inside the state machine must be spilled.
                    for &bi in blocks {
                        for inst in &self.func.blocks[bi].insts {
                            if let AirInst::Phi { incoming, .. } = inst {
                                for &(v, _) in incoming {
                                    if def_block.contains_key(&v) {
                                        self.cross_block_vals.insert(v);
                                    }
                                }
                            } else {
                                for_each_inst_operand(inst, &mut |v| {
                                    if let Some(&db) = def_block.get(&v) {
                                        if db != bi {
                                            self.cross_block_vals.insert(v);
                                        }
                                    }
                                });
                            }
                        }
                    }
                }
                StructuredNode::Break | StructuredNode::Continue | StructuredNode::Return => {}
            }
        }
    }

    fn emit_nodes(
        &mut self,
        nodes: &[StructuredNode],
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        for node in nodes {
            match node {
                StructuredNode::BasicBlock(bi) => {
                    self.emit_basic_block(*bi, out)?;
                }
                StructuredNode::PhiEdge { from, to } => {
                    self.emit_phi_edge(*from, *to, out)?;
                }
                StructuredNode::If {
                    cond_val,
                    then_body,
                    else_body,
                } => {
                    let cond = self.eval_bool(*cond_val, out)?;
                    if let Some(const_b) = self.try_eval_const_bool_expr(cond) {
                        let chosen = if const_b { then_body } else { else_body };
                        self.emit_nodes(chosen, out)?;
                    } else {
                        let mut accept = naga::Block::new();
                        self.push_scope();
                        self.emit_nodes(then_body, &mut accept)?;
                        self.pop_scope();

                        let mut reject = naga::Block::new();
                        self.push_scope();
                        self.emit_nodes(else_body, &mut reject)?;
                        self.pop_scope();

                        out.push(
                            naga::Statement::If {
                                condition: cond,
                                accept,
                                reject,
                            },
                            naga::Span::UNDEFINED,
                        );
                    }
                }
                StructuredNode::Switch {
                    cond_val,
                    cases,
                    default_body,
                } => {
                    let cond_ty = self.air.resolve_value(self.func, *cond_val)?.ty;
                    let raw_sel = self.eval_value(*cond_val, out)?;
                    let selector = self.normalize_switch_selector(raw_sel, cond_ty, out)?;
                    let case_mask = self.switch_case_mask(cond_ty);
                    if let Some(const_sel) = self.try_eval_const_u32_expr(selector) {
                        let mut matched: Option<&[StructuredNode]> = None;
                        for (vals, body_nodes) in cases {
                            if vals.iter().any(|&v| ((v as u32) & case_mask) == const_sel) {
                                matched = Some(body_nodes.as_slice());
                                break;
                            }
                        }
                        let chosen = matched.unwrap_or(default_body.as_slice());
                        self.emit_nodes(chosen, out)?;
                        continue;
                    }
                    let mut seen_u32: BTreeSet<u32> = BTreeSet::new();
                    let mut naga_cases = Vec::new();
                    for (vals, body_nodes) in cases {
                        let dedup_vals: Vec<u32> = vals
                            .iter()
                            .map(|&v| (v as u32) & case_mask)
                            .filter(|v| seen_u32.insert(*v))
                            .collect();
                        if dedup_vals.is_empty() {
                            continue;
                        }
                        for &v in &dedup_vals[..dedup_vals.len() - 1] {
                            naga_cases.push(naga::SwitchCase {
                                value: naga::SwitchValue::U32(v),
                                body: naga::Block::new(),
                                fall_through: true,
                            });
                        }
                        let mut cblk = naga::Block::new();
                        self.push_scope();
                        self.emit_nodes(body_nodes, &mut cblk)?;
                        self.pop_scope();
                        naga_cases.push(naga::SwitchCase {
                            value: naga::SwitchValue::U32(dedup_vals[dedup_vals.len() - 1]),
                            body: cblk,
                            fall_through: false,
                        });
                    }
                    let mut dblk = naga::Block::new();
                    self.push_scope();
                    self.emit_nodes(default_body, &mut dblk)?;
                    self.pop_scope();
                    naga_cases.push(naga::SwitchCase {
                        value: naga::SwitchValue::Default,
                        body: dblk,
                        fall_through: false,
                    });
                    out.push(
                        naga::Statement::Switch {
                            selector,
                            cases: naga_cases,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                StructuredNode::Loop { header: _, body } => {
                    let mut loop_body = naga::Block::new();
                    self.push_scope();
                    self.emit_nodes(body, &mut loop_body)?;
                    self.pop_scope();
                    out.push(
                        naga::Statement::Loop {
                            body: loop_body,
                            continuing: naga::Block::new(),
                            break_if: None,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                StructuredNode::Break => {
                    out.push(naga::Statement::Break, naga::Span::UNDEFINED);
                }
                StructuredNode::Continue => {
                    out.push(naga::Statement::Continue, naga::Span::UNDEFINED);
                }
                StructuredNode::Return => {
                    out.push(
                        naga::Statement::Return { value: None },
                        naga::Span::UNDEFINED,
                    );
                }
                StructuredNode::StateMachine { entry, blocks } => {
                    self.emit_state_machine(*entry, blocks, out)?;
                }
            }
        }
        Ok(())
    }

    fn emit_state_machine(
        &mut self,
        entry: BlockId,
        blocks: &[BlockId],
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        let prev_sm = self.in_state_machine;
        self.in_state_machine = true;

        let pc_var = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_air_pc".to_string()),
                ty: self.ty_u32,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        let done_var = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_air_done".to_string()),
                ty: self.ty_bool,
                init: None,
            },
            naga::Span::UNDEFINED,
        );

        let pc_ptr = self.add_pre_emit(naga::Expression::LocalVariable(pc_var));
        let done_ptr = self.add_pre_emit(naga::Expression::LocalVariable(done_var));
        let init_pc = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
            entry as u32,
        )));
        let init_done = self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(false)));
        out.push(
            naga::Statement::Store {
                pointer: pc_ptr,
                value: init_pc,
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::Store {
                pointer: done_ptr,
                value: init_done,
            },
            naga::Span::UNDEFINED,
        );

        let mut loop_body = naga::Block::new();
        let cur_pc = self.emit_expr(&mut loop_body, naga::Expression::Load { pointer: pc_ptr });

        let mut cases = Vec::with_capacity(blocks.len() + 1);
        for &bi in blocks {
            let mut cblk = naga::Block::new();
            // Fresh isolated scope per state-machine block (keeps only arg_values visible!).
            let saved_scopes = std::mem::take(&mut self.scope_stack);
            let saved_ptr_scopes = std::mem::take(&mut self.ptr_scope_stack);
            self.scope_stack = vec![self.arg_values.clone()];
            self.ptr_scope_stack = vec![HashMap::new()];

            self.emit_basic_block(bi, &mut cblk)?;

            // Emit state transition from block terminator.
            match self.func.blocks[bi].insts.last() {
                Some(AirInst::Br { dest }) => {
                    self.emit_phi_edge(bi, *dest, &mut cblk)?;
                    let next = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        *dest as u32,
                    )));
                    cblk.push(
                        naga::Statement::Store {
                            pointer: pc_ptr,
                            value: next,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                Some(AirInst::CondBr {
                    cond,
                    true_dest,
                    false_dest,
                }) => {
                    let c = self.eval_bool(*cond, &mut cblk)?;
                    let mut tb = naga::Block::new();
                    self.emit_phi_edge(bi, *true_dest, &mut tb)?;
                    let tv = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        *true_dest as u32,
                    )));
                    tb.push(
                        naga::Statement::Store {
                            pointer: pc_ptr,
                            value: tv,
                        },
                        naga::Span::UNDEFINED,
                    );
                    let mut fb = naga::Block::new();
                    self.emit_phi_edge(bi, *false_dest, &mut fb)?;
                    let fv = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        *false_dest as u32,
                    )));
                    fb.push(
                        naga::Statement::Store {
                            pointer: pc_ptr,
                            value: fv,
                        },
                        naga::Span::UNDEFINED,
                    );
                    cblk.push(
                        naga::Statement::If {
                            condition: c,
                            accept: tb,
                            reject: fb,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                Some(AirInst::Switch {
                    cond,
                    default_dest,
                    cases: sw_cases,
                }) => {
                    let cond_ty = self.air.resolve_value(self.func, *cond)?.ty;
                    let raw_sel = self.eval_value(*cond, &mut cblk)?;
                    let sel = self.normalize_switch_selector(raw_sel, cond_ty, &mut cblk)?;
                    let case_mask = self.switch_case_mask(cond_ty);
                    let mut target_vals: BTreeMap<BlockId, Vec<u32>> = BTreeMap::new();
                    let mut seen = BTreeSet::new();
                    for &(val, dst) in sw_cases {
                        let masked = (val as u32) & case_mask;
                        if seen.insert(masked) {
                            target_vals.entry(dst).or_default().push(masked);
                        }
                    }
                    let mut ncases = Vec::new();
                    for (dst, vals) in target_vals {
                        if dst == *default_dest || vals.is_empty() {
                            continue;
                        }
                        for &v in &vals[..vals.len() - 1] {
                            ncases.push(naga::SwitchCase {
                                value: naga::SwitchValue::U32(v),
                                body: naga::Block::new(),
                                fall_through: true,
                            });
                        }
                        let mut arm = naga::Block::new();
                        self.emit_phi_edge(bi, dst, &mut arm)?;
                        let nv = self.add_pre_emit(naga::Expression::Literal(
                            naga::Literal::U32(dst as u32),
                        ));
                        arm.push(
                            naga::Statement::Store {
                                pointer: pc_ptr,
                                value: nv,
                            },
                            naga::Span::UNDEFINED,
                        );
                        ncases.push(naga::SwitchCase {
                            value: naga::SwitchValue::U32(vals[vals.len() - 1]),
                            body: arm,
                            fall_through: false,
                        });
                    }
                    let mut darm = naga::Block::new();
                    self.emit_phi_edge(bi, *default_dest, &mut darm)?;
                    let dv = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        *default_dest as u32,
                    )));
                    darm.push(
                        naga::Statement::Store {
                            pointer: pc_ptr,
                            value: dv,
                        },
                        naga::Span::UNDEFINED,
                    );
                    ncases.push(naga::SwitchCase {
                        value: naga::SwitchValue::Default,
                        body: darm,
                        fall_through: false,
                    });
                    cblk.push(
                        naga::Statement::Switch {
                            selector: sel,
                            cases: ncases,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                _ => {
                    let t = self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(true)));
                    cblk.push(
                        naga::Statement::Store {
                            pointer: done_ptr,
                            value: t,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
            }

            self.scope_stack = saved_scopes;
            self.ptr_scope_stack = saved_ptr_scopes;

            cases.push(naga::SwitchCase {
                value: naga::SwitchValue::U32(bi as u32),
                body: cblk,
                fall_through: false,
            });
        }
        let mut def_blk = naga::Block::new();
        let t = self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(true)));
        def_blk.push(
            naga::Statement::Store {
                pointer: done_ptr,
                value: t,
            },
            naga::Span::UNDEFINED,
        );
        cases.push(naga::SwitchCase {
            value: naga::SwitchValue::Default,
            body: def_blk,
            fall_through: false,
        });

        loop_body.push(
            naga::Statement::Switch {
                selector: cur_pc,
                cases,
            },
            naga::Span::UNDEFINED,
        );
        let is_done = self.emit_expr(
            &mut loop_body,
            naga::Expression::Load { pointer: done_ptr },
        );
        let mut brk_blk = naga::Block::new();
        brk_blk.push(naga::Statement::Break, naga::Span::UNDEFINED);
        loop_body.push(
            naga::Statement::If {
                condition: is_done,
                accept: brk_blk,
                reject: naga::Block::new(),
            },
            naga::Span::UNDEFINED,
        );

        out.push(
            naga::Statement::Loop {
                body: loop_body,
                continuing: naga::Block::new(),
                break_if: None,
            },
            naga::Span::UNDEFINED,
        );
        self.in_state_machine = prev_sm;
        Ok(())
    }

    fn emit_phi_edge(
        &mut self,
        from: BlockId,
        to: BlockId,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        let Some(phis) = self.block_phis.get(&to).cloned() else {
            return Ok(());
        };
        // Evaluate all incoming RHS values FIRST (parallel PHI copy semantics!).
        enum PendingPhi {
            Value(naga::Handle<naga::LocalVariable>, naga::Handle<naga::Expression>),
            Ptr(naga::Handle<naga::LocalVariable>, naga::Handle<naga::Expression>),
        }
        let mut pending = Vec::new();
        for (res_id, ty_id, incoming) in phis {
            let Some(&(src_val, _)) = incoming.iter().find(|&&(_, b)| b == from) else {
                continue;
            };
            if matches!(self.air.get_type(ty_id), Ok(AirType::Pointer { .. })) {
                if let Some(&ppv) = self.ptr_phi_vars.get(&res_id) {
                    let pinfo = self.eval_ptr(src_val, out)?;
                    let off_expr = self.offset_to_u32_expr(pinfo.offset, out);
                    pending.push(PendingPhi::Ptr(ppv.offset_var, off_expr));
                }
            } else if let Some(&lv) = self.spill_vars.get(&res_id) {
                let rhs = self.eval_value(src_val, out)?;
                pending.push(PendingPhi::Value(lv, rhs));
            }
        }
        for p in pending {
            match p {
                PendingPhi::Value(lv, rhs) | PendingPhi::Ptr(lv, rhs) => {
                    let ptr = self.add_pre_emit(naga::Expression::LocalVariable(lv));
                    out.push(
                        naga::Statement::Store {
                            pointer: ptr,
                            value: rhs,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
            }
        }
        Ok(())
    }

    fn emit_basic_block(&mut self, bi: BlockId, out: &mut naga::Block) -> Result<(), AirError> {
        let insts = self.func.blocks[bi].insts.clone();
        for inst in &insts {
            if inst.is_terminator() {
                break;
            }
            if self.naga_fn.expressions.len() > MAX_NAGA_EXPRS {
                return Err(AirError::Lower(
                    "emitted Naga expression budget exceeded".to_string(),
                ));
            }
            self.emit_inst(inst, out)?;
        }
        Ok(())
    }

    fn emit_entry_arg_adapters(&mut self, out: &mut naga::Block) -> Result<(), AirError> {
        for (i, meta) in self.arg_meta.iter().enumerate() {
            let Some(builtin) = meta.builtin else {
                continue;
            };
            let arg_val_id = self.func.arg_value_base + i;
            let param_ty = self.func.param_tys[i];
            let Some(&raw_expr) = self.arg_values.get(&arg_val_id) else {
                continue;
            };

            let mut expr = raw_expr;
            if builtin == AirBuiltin::GridSize {
                let wg = self.get_or_add_builtin(AirBuiltin::WorkgroupSize, param_ty)?;
                expr = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Multiply,
                        left: raw_expr,
                        right: wg,
                    },
                );
            }

            let base_is_vec3 = !matches!(
                builtin,
                AirBuiltin::LocalInvocationIndex
                    | AirBuiltin::SubgroupLocalInvocationId
                    | AirBuiltin::SubgroupSize
                    | AirBuiltin::SubgroupId
                    | AirBuiltin::NumSubgroups
            );
            if base_is_vec3 {
                match self.air.get_type(param_ty)? {
                    AirType::Int(_) => {
                        expr = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: expr,
                                index: 0,
                            },
                        );
                    }
                    AirType::Vector { len: 2, .. } => {
                        expr = self.emit_expr(
                            out,
                            naga::Expression::Swizzle {
                                size: naga::VectorSize::Bi,
                                vector: expr,
                                pattern: [
                                    naga::SwizzleComponent::X,
                                    naga::SwizzleComponent::Y,
                                    naga::SwizzleComponent::X,
                                    naga::SwizzleComponent::X,
                                ],
                            },
                        );
                    }
                    _ => {}
                }
            }
            self.arg_values.insert(arg_val_id, expr);
            self.scope_stack[0].insert(arg_val_id, expr);
        }
        Ok(())
    }

    fn emit_inst(&mut self, inst: &AirInst, out: &mut naga::Block) -> Result<(), AirError> {
        match inst {
            AirInst::Phi { result, ty, .. } => {
                // Load current value from the PHI's `LocalVariable` into current lexical scope!
                if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                    if let Some(&ppv) = self.ptr_phi_vars.get(result) {
                        let ptr = self.add_pre_emit(naga::Expression::LocalVariable(ppv.offset_var));
                        let off = self.emit_expr(out, naga::Expression::Load { pointer: ptr });
                        if let Some(top) = self.ptr_scope_stack.last_mut() {
                            top.insert(
                                *result,
                                PtrInfo {
                                    base: ppv.base,
                                    offset: ByteOffset::Dynamic(off),
                                },
                            );
                        }
                    }
                } else if let Some(&lv) = self.spill_vars.get(result) {
                    let ptr = self.add_pre_emit(naga::Expression::LocalVariable(lv));
                    let loaded = self.emit_expr(out, naga::Expression::Load { pointer: ptr });
                    // Insert into lexical scope only (no need to store back to itself).
                    if let Some(top) = self.scope_stack.last_mut() {
                        top.insert(*result, loaded);
                    }
                }
            }
            AirInst::Alloca { .. } => {
                // Already allocated in `prescan_ssa_and_allocas`.
            }
            AirInst::Gep {
                result,
                source_elem_ty,
                base,
                indices,
                ..
            } => {
                let pinfo = self.compute_gep(*base, *source_elem_ty, indices, out, 0)?;
                self.bind_ptr(*result, pinfo, out);
            }
            AirInst::Load {
                result, ty, ptr, ..
            } => {
                let pinfo = self.eval_ptr(*ptr, out)?;
                if matches!(self.air.get_type(*ty)?, AirType::Pointer { .. }) {
                    let slot_off = match pinfo.offset {
                        ByteOffset::Const(c) => Some(c),
                        ByteOffset::WordDynamic(_) | ByteOffset::Dynamic(_) => None,
                    };
                    let loaded_base = match pinfo.base {
                        PtrBase::Local { local } => self
                            .alloca_stored_ptr_base
                            .get(&(local, slot_off))
                            .or_else(|| self.alloca_stored_ptr_base.get(&(local, None)))
                            .copied()
                            .or_else(|| self.ptr_bases.get(result).copied())
                            .unwrap_or(PtrBase::Null),
                        _ => self.ptr_bases.get(result).copied().unwrap_or(PtrBase::Null),
                    };
                    let off = self.load_u32_word(pinfo.base, pinfo.offset, out)?;
                    self.bind_ptr(
                        *result,
                        PtrInfo {
                            base: loaded_base,
                            offset: ByteOffset::Dynamic(off),
                        },
                        out,
                    );
                } else {
                    let val = self.emit_mem_load(pinfo, *ty, out, 0)?;
                    self.bind_val(*result, val, out);
                }
            }
            AirInst::Store { ptr, val, .. } => {
                let pinfo = self.eval_ptr(*ptr, out)?;
                let val_ty = self.air.resolve_value(self.func, *val)?.ty;
                if matches!(self.air.get_type(val_ty)?, AirType::Pointer { .. }) {
                    let stored_ptr = self.eval_ptr(*val, out)?;
                    if let PtrBase::Local { local } = pinfo.base {
                        if stored_ptr.base != PtrBase::Null {
                            let slot_off = match pinfo.offset {
                                ByteOffset::Const(c) => Some(c),
                                ByteOffset::WordDynamic(_) | ByteOffset::Dynamic(_) => None,
                            };
                            let key = (local, slot_off);
                            if let Some(&prev) = self.alloca_stored_ptr_base.get(&key) {
                                if prev != stored_ptr.base {
                                    return Err(AirError::Lower(
                                        "conflicting pointer bases stored into same alloca slot"
                                            .to_string(),
                                    ));
                                }
                            } else {
                                self.alloca_stored_ptr_base.insert(key, stored_ptr.base);
                            }
                            self.alloca_stored_ptr_base
                                .entry((local, None))
                                .or_insert(stored_ptr.base);
                        }
                    }
                    let off = self.offset_to_u32_expr(stored_ptr.offset, out);
                    self.store_u32_word(pinfo.base, pinfo.offset, off, out)?;
                } else {
                    let rhs = self.eval_value(*val, out)?;
                    self.emit_mem_store(pinfo, val_ty, rhs, out, 0)?;
                }
            }
            AirInst::BinOp {
                result,
                ty,
                op,
                lhs,
                rhs,
            } => {
                let l = self.eval_value(*lhs, out)?;
                let r = self.eval_value(*rhs, out)?;
                let v = self.emit_binop(*op, *ty, l, r, out)?;
                self.bind_val(*result, v, out);
            }
            AirInst::UnOp {
                result,
                op: UnOp::FNeg,
                operand,
                ..
            } => {
                let x = self.eval_value(*operand, out)?;
                let v = self.emit_expr(
                    out,
                    naga::Expression::Unary {
                        op: naga::UnaryOperator::Negate,
                        expr: x,
                    },
                );
                self.bind_val(*result, v, out);
            }
            AirInst::Cast {
                result,
                ty,
                op,
                operand,
            } => {
                self.emit_cast(*result, *ty, *op, *operand, out)?;
            }
            AirInst::Cmp {
                result,
                pred,
                lhs,
                rhs,
                ..
            } => {
                let op_ty = self.air.resolve_value(self.func, *lhs)?.ty;
                let v = if matches!(self.air.get_type(op_ty)?, AirType::Pointer { .. }) {
                    let pl = self.eval_ptr(*lhs, out)?;
                    let pr = self.eval_ptr(*rhs, out)?;
                    if pl.base != pr.base {
                        match pred {
                            CmpPred::IEq => self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::Bool(false),
                            )),
                            CmpPred::INe => self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::Bool(true),
                            )),
                            _ => {
                                return Err(AirError::Lower(
                                    "ordered pointer comparison across different buffers is unsupported"
                                        .to_string(),
                                ));
                            }
                        }
                    } else {
                        let ol = self.offset_to_u32_expr(pl.offset, out);
                        let or = self.offset_to_u32_expr(pr.offset, out);
                        let nop = match pred {
                            CmpPred::IEq => naga::BinaryOperator::Equal,
                            CmpPred::INe => naga::BinaryOperator::NotEqual,
                            CmpPred::IUgt | CmpPred::ISgt => naga::BinaryOperator::Greater,
                            CmpPred::IUge | CmpPred::ISge => naga::BinaryOperator::GreaterEqual,
                            CmpPred::IUlt | CmpPred::ISlt => naga::BinaryOperator::Less,
                            CmpPred::IUle | CmpPred::ISle => naga::BinaryOperator::LessEqual,
                            _ => {
                                return Err(AirError::Lower(
                                    "invalid pointer comparison predicate".to_string(),
                                ));
                            }
                        };
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: nop,
                                left: ol,
                                right: or,
                            },
                        )
                    }
                } else {
                    let l = self.eval_value(*lhs, out)?;
                    let r = self.eval_value(*rhs, out)?;
                    self.emit_cmp(*pred, op_ty, l, r, out)?
                };
                self.bind_val(*result, v, out);
            }
            AirInst::Select {
                result,
                ty,
                cond,
                true_val,
                false_val,
            } => {
                if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                    let pt = self.eval_ptr(*true_val, out)?;
                    let pf = self.eval_ptr(*false_val, out)?;
                    if pt.base != pf.base {
                        return Err(AirError::Lower(
                            "select between pointers from different address spaces/buffers is unsupported"
                                .to_string(),
                        ));
                    }
                    let c = self.eval_bool(*cond, out)?;
                    let ot = self.offset_to_u32_expr(pt.offset, out);
                    let of = self.offset_to_u32_expr(pf.offset, out);
                    let sel_off = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: c,
                            accept: ot,
                            reject: of,
                        },
                    );
                    self.bind_ptr(
                        *result,
                        PtrInfo {
                            base: pt.base,
                            offset: ByteOffset::Dynamic(sel_off),
                        },
                        out,
                    );
                } else {
                    let c = self.eval_value(*cond, out)?;
                    let t = self.eval_value(*true_val, out)?;
                    let f = self.eval_value(*false_val, out)?;
                    let v = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: c,
                            accept: t,
                            reject: f,
                        },
                    );
                    self.bind_val(*result, v, out);
                }
            }
            AirInst::ExtractElement {
                result,
                vec,
                index,
                ..
            } => {
                let v = self.eval_value(*vec, out)?;
                let elem = if let Some(ci) = self.const_u32(*index) {
                    self.emit_expr(
                        out,
                        naga::Expression::AccessIndex { base: v, index: ci },
                    )
                } else {
                    let idx = self.eval_value(*index, out)?;
                    self.emit_expr(out, naga::Expression::Access { base: v, index: idx })
                };
                self.bind_val(*result, elem, out);
            }
            AirInst::InsertElement {
                result,
                ty,
                vec,
                elem,
                index,
            } => {
                let AirType::Vector { len, .. } = self.air.get_type(*ty)? else {
                    return Err(AirError::Lower(
                        "insertelement on non-vector".to_string(),
                    ));
                };
                let nty = self.lower_value_type(*ty)?;
                let base_v = self.eval_value(*vec, out)?;
                let ins_e = self.eval_value(*elem, out)?;
                if let Some(ci) = self.const_u32(*index) {
                    let mut comps = Vec::with_capacity(*len as usize);
                    for i in 0..*len {
                        if i == ci {
                            comps.push(ins_e);
                        } else {
                            comps.push(self.emit_expr(
                                out,
                                naga::Expression::AccessIndex {
                                    base: base_v,
                                    index: i,
                                },
                            ));
                        }
                    }
                    let res = self.emit_expr(
                        out,
                        naga::Expression::Compose {
                            ty: nty,
                            components: comps,
                        },
                    );
                    self.bind_val(*result, res, out);
                } else {
                    let idx = self.eval_value(*index, out)?;
                    let mut comps = Vec::with_capacity(*len as usize);
                    for i in 0..*len {
                        let orig = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: base_v,
                                index: i,
                            },
                        );
                        let ci = self.add_pre_emit(naga::Expression::Literal(
                            naga::Literal::U32(i),
                        ));
                        let eq = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Equal,
                                left: idx,
                                right: ci,
                            },
                        );
                        comps.push(self.emit_expr(
                            out,
                            naga::Expression::Select {
                                condition: eq,
                                accept: ins_e,
                                reject: orig,
                            },
                        ));
                    }
                    let res = self.emit_expr(
                        out,
                        naga::Expression::Compose {
                            ty: nty,
                            components: comps,
                        },
                    );
                    self.bind_val(*result, res, out);
                }
            }
            AirInst::ShuffleVector {
                result,
                ty,
                v1,
                v2,
                mask,
            } => {
                let v1_ty = self.air.resolve_value(self.func, *v1)?.ty;
                let AirType::Vector { len: len1, .. } = self.air.get_type(v1_ty)? else {
                    return Err(AirError::Lower("shufflevector on non-vector".to_string()));
                };
                let AirType::Vector {
                    elem: out_elem,
                    len: out_len,
                } = self.air.get_type(*ty)?
                else {
                    return Err(AirError::Lower(
                        "shufflevector result must be vector".to_string(),
                    ));
                };
                let a = self.eval_value(*v1, out)?;
                let b = self.eval_value(*v2, out)?;
                let mask_lanes = self.extract_const_int_vec(*mask, *out_len as usize)?;
                if mask_lanes.len() != *out_len as usize {
                    return Err(AirError::Lower(
                        "shufflevector mask length mismatch".to_string(),
                    ));
                }
                let two_len1 = len1
                    .checked_mul(2)
                    .ok_or_else(|| AirError::Lower("shufflevector length overflow".to_string()))?;
                let nty = self.lower_value_type(*ty)?;
                let elem_nty = self.lower_value_type(*out_elem)?;
                let mut comps = Vec::with_capacity((*out_len as usize).min(64));
                for m in mask_lanes {
                    if let Some(idx) = m {
                        if idx < *len1 {
                            comps.push(self.emit_expr(
                                out,
                                naga::Expression::AccessIndex {
                                    base: a,
                                    index: idx,
                                },
                            ));
                        } else if idx < two_len1 {
                            comps.push(self.emit_expr(
                                out,
                                naga::Expression::AccessIndex {
                                    base: b,
                                    index: idx - *len1,
                                },
                            ));
                        } else {
                            comps.push(self.add_pre_emit(naga::Expression::ZeroValue(elem_nty)));
                        }
                    } else {
                        comps.push(self.add_pre_emit(naga::Expression::ZeroValue(elem_nty)));
                    }
                }
                let res = self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                );
                self.bind_val(*result, res, out);
            }
            AirInst::ExtractValue {
                result,
                agg,
                indices,
                ..
            } => {
                let mut cur = self.eval_value(*agg, out)?;
                for &idx in indices {
                    cur = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: cur,
                            index: idx,
                        },
                    );
                }
                self.bind_val(*result, cur, out);
            }
            AirInst::InsertValue {
                result,
                ty,
                agg,
                elem,
                indices,
            } => {
                let base_val = self.eval_value(*agg, out)?;
                let ins_val = self.eval_value(*elem, out)?;
                let res = self.emit_insert_value(*ty, base_val, ins_val, indices, out)?;
                self.bind_val(*result, res, out);
            }
            AirInst::Freeze { result, val, .. } => {
                let v = self.eval_value(*val, out)?;
                self.bind_val(*result, v, out);
            }
            AirInst::AtomicRmw {
                result,
                op,
                ptr,
                val,
                ..
            } => {
                let pinfo = self.eval_ptr(*ptr, out)?;
                let v = self.eval_value(*val, out)?;
                let res = self.emit_atomic_rmw(pinfo, *op, v, out)?;
                self.bind_val(*result, res, out);
            }
            AirInst::Fence => {
                out.push(
                    naga::Statement::MemoryBarrier(
                        naga::Barrier::WORK_GROUP | naga::Barrier::STORAGE,
                    ),
                    naga::Span::UNDEFINED,
                );
            }
            AirInst::Call {
                result,
                ty,
                callee,
                args,
            } => {
                self.emit_call(*result, *ty, *callee, args, out)?;
            }
            AirInst::Ret { .. }
            | AirInst::Br { .. }
            | AirInst::CondBr { .. }
            | AirInst::Switch { .. }
            | AirInst::Unreachable => {}
        }
        Ok(())
    }

    fn emit_insert_value(
        &mut self,
        agg_ty: TypeId,
        base: naga::Handle<naga::Expression>,
        elem: naga::Handle<naga::Expression>,
        indices: &[u32],
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if indices.is_empty() {
            return Ok(elem);
        }
        let target = indices[0];
        let rest = &indices[1..];
        let nty = self.lower_value_type(agg_ty)?;
        match self.air.get_type(agg_ty)?.clone() {
            AirType::Struct { fields, .. } => {
                let mut comps = Vec::with_capacity(fields.len());
                for (i, &fty) in fields.iter().enumerate() {
                    let old_f = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base,
                            index: i as u32,
                        },
                    );
                    if i as u32 == target {
                        comps.push(self.emit_insert_value(fty, old_f, elem, rest, out)?);
                    } else {
                        comps.push(old_f);
                    }
                }
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                ))
            }
            AirType::Array { elem: ety, len } => {
                let len32 = u32::try_from(len)
                    .map_err(|_| AirError::Lower("array length exceeds u32".to_string()))?;
                let mut comps = Vec::with_capacity(len32 as usize);
                for i in 0..len32 {
                    let old_e = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex { base, index: i },
                    );
                    if i == target {
                        comps.push(self.emit_insert_value(ety, old_e, elem, rest, out)?);
                    } else {
                        comps.push(old_e);
                    }
                }
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                ))
            }
            _ => Err(AirError::Lower(
                "insertvalue on non-aggregate type".to_string(),
            )),
        }
    }

    fn emit_binop(
        &mut self,
        op: BinOp,
        ty_id: TypeId,
        lhs: naga::Handle<naga::Expression>,
        rhs: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let elem_bits = self.int_elem_bits(ty_id);
        let is_bool = elem_bits == Some(1);

        let res = match op {
            BinOp::Add | BinOp::FAdd => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: lhs,
                    right: rhs,
                },
            ),
            BinOp::Sub | BinOp::FSub => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Subtract,
                    left: lhs,
                    right: rhs,
                },
            ),
            BinOp::Mul | BinOp::FMul => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: lhs,
                    right: rhs,
                },
            ),
            BinOp::UDiv => {
                let ml = self.mask_narrow_uint(lhs, ty_id, out)?;
                let mr = self.mask_narrow_uint(rhs, ty_id, out)?;
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Divide,
                        left: ml,
                        right: mr,
                    },
                )
            }
            BinOp::FDiv => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Divide,
                    left: lhs,
                    right: rhs,
                },
            ),
            BinOp::URem => {
                let ml = self.mask_narrow_uint(lhs, ty_id, out)?;
                let mr = self.mask_narrow_uint(rhs, ty_id, out)?;
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Modulo,
                        left: ml,
                        right: mr,
                    },
                )
            }
            BinOp::FRem => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Modulo,
                    left: lhs,
                    right: rhs,
                },
            ),
            BinOp::SDiv | BinOp::SRem => {
                let sl = self.as_signed(lhs, ty_id, out)?;
                let sr = self.as_signed(rhs, ty_id, out)?;
                let nop = if op == BinOp::SDiv {
                    naga::BinaryOperator::Divide
                } else {
                    naga::BinaryOperator::Modulo
                };
                let sv = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: nop,
                        left: sl,
                        right: sr,
                    },
                );
                self.bitcast_kind(sv, naga::ScalarKind::Uint, out)
            }
            BinOp::Shl => {
                // WGSL requires shift count < 32 (mask with 31u to prevent Chrome Tint validation error).
                let sh_mask = self.splat_u32_like(ty_id, 31, out)?;
                let r_m = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: rhs,
                        right: sh_mask,
                    },
                );
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: lhs,
                        right: r_m,
                    },
                )
            }
            BinOp::LShr => {
                let ml = self.mask_narrow_uint(lhs, ty_id, out)?;
                let sh_mask = self.splat_u32_like(ty_id, 31, out)?;
                let r_m = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: rhs,
                        right: sh_mask,
                    },
                );
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: ml,
                        right: r_m,
                    },
                )
            }
            BinOp::AShr => {
                let sl = self.as_signed(lhs, ty_id, out)?;
                let sh_mask = self.splat_u32_like(ty_id, 31, out)?;
                let r_m = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: rhs,
                        right: sh_mask,
                    },
                );
                let sv = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: sl,
                        right: r_m,
                    },
                );
                self.bitcast_kind(sv, naga::ScalarKind::Uint, out)
            }
            // Note: In WGSL, `&` and `|` work on BOTH scalar `bool` AND `vecN<bool>` (whereas `&&`/`||` are illegal on vectors!).
            BinOp::And => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: lhs,
                    right: rhs,
                },
            ),
            BinOp::Or => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::InclusiveOr,
                    left: lhs,
                    right: rhs,
                },
            ),
            BinOp::Xor => {
                if is_bool {
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::NotEqual,
                            left: lhs,
                            right: rhs,
                        },
                    )
                } else {
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::ExclusiveOr,
                            left: lhs,
                            right: rhs,
                        },
                    )
                }
            }
        };

        // Keep narrow integers cleanly masked after arithmetic.
        if matches!(elem_bits, Some(b) if b > 1 && b < 32) {
            return self.mask_narrow_uint(res, ty_id, out);
        }
        Ok(res)
    }

    fn emit_cmp(
        &mut self,
        pred: CmpPred,
        op_ty: TypeId,
        lhs: naga::Handle<naga::Expression>,
        rhs: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let is_bool_op = self.int_elem_bits(op_ty) == Some(1);
        let is_signed = matches!(
            pred,
            CmpPred::ISgt | CmpPred::ISge | CmpPred::ISlt | CmpPred::ISle
        );
        let is_ordered_int = matches!(
            pred,
            CmpPred::IUgt
                | CmpPred::IUge
                | CmpPred::IUlt
                | CmpPred::IUle
                | CmpPred::ISgt
                | CmpPred::ISge
                | CmpPred::ISlt
                | CmpPred::ISle
        );
        let (l, r) = if is_bool_op && is_ordered_int {
            // Convert `bool` / `vecN<bool>` to `u32` / `i32` before ordered comparison.
            let one = self.splat_u32_like(op_ty, if is_signed { u32::MAX } else { 1 }, out)?;
            let zero = self.splat_u32_like(op_ty, 0, out)?;
            let lu = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: lhs,
                    accept: one,
                    reject: zero,
                },
            );
            let ru = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: rhs,
                    accept: one,
                    reject: zero,
                },
            );
            if is_signed {
                (
                    self.bitcast_kind(lu, naga::ScalarKind::Sint, out),
                    self.bitcast_kind(ru, naga::ScalarKind::Sint, out),
                )
            } else {
                (lu, ru)
            }
        } else if is_signed {
            (
                self.as_signed(lhs, op_ty, out)?,
                self.as_signed(rhs, op_ty, out)?,
            )
        } else if matches!(self.int_elem_bits(op_ty), Some(b) if b > 1 && b < 32) {
            (
                self.mask_narrow_uint(lhs, op_ty, out)?,
                self.mask_narrow_uint(rhs, op_ty, out)?,
            )
        } else {
            (lhs, rhs)
        };

        let mut make_const_bool = |ctx: &mut Self, b: bool| -> Result<naga::Handle<naga::Expression>, AirError> {
            let scalar = ctx.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(b)));
            if let AirType::Vector { len, .. } = ctx.air.get_type(op_ty)? {
                let vs = to_vec_size(*len)?;
                Ok(ctx.emit_expr(out, naga::Expression::Splat { size: vs, value: scalar }))
            } else {
                Ok(scalar)
            }
        };

        match pred {
            CmpPred::FFalse => return make_const_bool(self, false),
            CmpPred::FTrue => return make_const_bool(self, true),
            CmpPred::FOrd => {
                // Both non-NaN: (l == l) & (r == r) (`&` works for both scalar bool and vecN<bool>!)
                let a = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Equal,
                        left: l,
                        right: l,
                    },
                );
                let b = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Equal,
                        left: r,
                        right: r,
                    },
                );
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: a,
                        right: b,
                    },
                ));
            }
            CmpPred::FUno => {
                let a = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::NotEqual,
                        left: l,
                        right: l,
                    },
                );
                let b = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::NotEqual,
                        left: r,
                        right: r,
                    },
                );
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: a,
                        right: b,
                    },
                ));
            }
            CmpPred::FOne => {
                // Ordered not-equal: (l != r) & (l == l) & (r == r)
                let ne = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::NotEqual,
                        left: l,
                        right: r,
                    },
                );
                let ord_l = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Equal,
                        left: l,
                        right: l,
                    },
                );
                let ord_r = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Equal,
                        left: r,
                        right: r,
                    },
                );
                let ord = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: ord_l,
                        right: ord_r,
                    },
                );
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: ne,
                        right: ord,
                    },
                ));
            }
            CmpPred::FUeq | CmpPred::FUgt | CmpPred::FUge | CmpPred::FUlt | CmpPred::FUle => {
                // Unordered comparisons return true if either operand is NaN: (l op r) | (l != l) | (r != r)
                let nop = match pred {
                    CmpPred::FUeq => naga::BinaryOperator::Equal,
                    CmpPred::FUgt => naga::BinaryOperator::Greater,
                    CmpPred::FUge => naga::BinaryOperator::GreaterEqual,
                    CmpPred::FUlt => naga::BinaryOperator::Less,
                    CmpPred::FUle => naga::BinaryOperator::LessEqual,
                    _ => unreachable!(),
                };
                let cmp = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: nop,
                        left: l,
                        right: r,
                    },
                );
                let nan_l = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::NotEqual,
                        left: l,
                        right: l,
                    },
                );
                let nan_r = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::NotEqual,
                        left: r,
                        right: r,
                    },
                );
                let any_nan = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: nan_l,
                        right: nan_r,
                    },
                );
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: cmp,
                        right: any_nan,
                    },
                ));
            }
            _ => {}
        }

        let nop = match pred {
            CmpPred::FOeq | CmpPred::IEq => naga::BinaryOperator::Equal,
            CmpPred::FUne | CmpPred::INe => naga::BinaryOperator::NotEqual,
            CmpPred::FOgt | CmpPred::IUgt | CmpPred::ISgt => naga::BinaryOperator::Greater,
            CmpPred::FOge | CmpPred::IUge | CmpPred::ISge => naga::BinaryOperator::GreaterEqual,
            CmpPred::FOlt | CmpPred::IUlt | CmpPred::ISlt => naga::BinaryOperator::Less,
            CmpPred::FOle | CmpPred::IUle | CmpPred::ISle => naga::BinaryOperator::LessEqual,
            _ => unreachable!(),
        };

        Ok(self.emit_expr(
            out,
            naga::Expression::Binary {
                op: nop,
                left: l,
                right: r,
            },
        ))
    }

    fn emit_cast(
        &mut self,
        result: ValueId,
        dst_ty: TypeId,
        op: CastOp,
        operand: ValueId,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        let src_ty = self.air.resolve_value(self.func, operand)?.ty;
        match op {
            CastOp::AddrSpaceCast => {
                let p = self.eval_ptr(operand, out)?;
                self.bind_ptr(result, p, out);
                return Ok(());
            }
            CastOp::BitCast => {
                if matches!(self.air.get_type(dst_ty)?, AirType::Pointer { .. }) {
                    let p = self.eval_ptr(operand, out)?;
                    self.bind_ptr(result, p, out);
                    return Ok(());
                }
                let src = self.eval_value(operand, out)?;
                let v = self.emit_value_bitcast(src, src_ty, dst_ty, out)?;
                self.bind_val(result, v, out);
                return Ok(());
            }
            CastOp::PtrToInt => {
                let p = self.eval_ptr(operand, out)?;
                let off = self.offset_to_u32_expr(p.offset, out);
                self.bind_val(result, off, out);
                return Ok(());
            }
            CastOp::IntToPtr => {
                let off = self.eval_value(operand, out)?;
                self.bind_ptr(
                    result,
                    PtrInfo {
                        base: PtrBase::Null,
                        offset: ByteOffset::Dynamic(off),
                    },
                    out,
                );
                return Ok(());
            }
            _ => {}
        }

        let src = self.eval_value(operand, out)?;
        let res = match op {
            CastOp::Trunc => {
                let dst_bits = self.int_elem_bits(dst_ty);
                if dst_bits == Some(1) {
                    let one = self.splat_u32_like(src_ty, 1, out)?;
                    let zero = self.splat_u32_like(src_ty, 0, out)?;
                    let masked = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: src,
                            right: one,
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::NotEqual,
                            left: masked,
                            right: zero,
                        },
                    )
                } else {
                    self.mask_narrow_uint(src, dst_ty, out)?
                }
            }
            CastOp::ZExt => {
                if self.int_elem_bits(src_ty) == Some(1) {
                    let one = self.splat_u32_like(dst_ty, 1, out)?;
                    let zero = self.splat_u32_like(dst_ty, 0, out)?;
                    self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: src,
                            accept: one,
                            reject: zero,
                        },
                    )
                } else {
                    self.mask_narrow_uint(src, src_ty, out)?
                }
            }
            CastOp::SExt => {
                if self.int_elem_bits(src_ty) == Some(1) {
                    let all_ones = self.splat_u32_like(dst_ty, u32::MAX, out)?;
                    let zero = self.splat_u32_like(dst_ty, 0, out)?;
                    let ext = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: src,
                            accept: all_ones,
                            reject: zero,
                        },
                    );
                    self.mask_narrow_uint(ext, dst_ty, out)?
                } else {
                    let s = self.as_signed(src, src_ty, out)?;
                    let u = self.bitcast_kind(s, naga::ScalarKind::Uint, out);
                    self.mask_narrow_uint(u, dst_ty, out)?
                }
            }
            CastOp::UiToFp => {
                let m = if self.int_elem_bits(src_ty) == Some(1) {
                    let one = self.splat_u32_like(src_ty, 1, out)?;
                    let zero = self.splat_u32_like(src_ty, 0, out)?;
                    self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: src,
                            accept: one,
                            reject: zero,
                        },
                    )
                } else {
                    self.mask_narrow_uint(src, src_ty, out)?
                };
                self.emit_expr(
                    out,
                    naga::Expression::As {
                        expr: m,
                        kind: naga::ScalarKind::Float,
                        convert: Some(4),
                    },
                )
            }
            CastOp::SiToFp => {
                let s = if self.int_elem_bits(src_ty) == Some(1) {
                    let all_ones = self.splat_u32_like(src_ty, u32::MAX, out)?;
                    let zero = self.splat_u32_like(src_ty, 0, out)?;
                    let u = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: src,
                            accept: all_ones,
                            reject: zero,
                        },
                    );
                    self.bitcast_kind(u, naga::ScalarKind::Sint, out)
                } else {
                    self.as_signed(src, src_ty, out)?
                };
                self.emit_expr(
                    out,
                    naga::Expression::As {
                        expr: s,
                        kind: naga::ScalarKind::Float,
                        convert: Some(4),
                    },
                )
            }
            CastOp::FpToUi => {
                let u = self.emit_expr(
                    out,
                    naga::Expression::As {
                        expr: src,
                        kind: naga::ScalarKind::Uint,
                        convert: Some(4),
                    },
                );
                self.mask_narrow_uint(u, dst_ty, out)?
            }
            CastOp::FpToSi => {
                let s = self.emit_expr(
                    out,
                    naga::Expression::As {
                        expr: src,
                        kind: naga::ScalarKind::Sint,
                        convert: Some(4),
                    },
                );
                let u = self.bitcast_kind(s, naga::ScalarKind::Uint, out);
                self.mask_narrow_uint(u, dst_ty, out)?
            }
            CastOp::FpTrunc | CastOp::FpExt => {
                // Half/Float/Double are all represented as f32 in universal core WebGPU mode.
                src
            }
            CastOp::BitCast | CastOp::AddrSpaceCast | CastOp::PtrToInt | CastOp::IntToPtr => {
                unreachable!()
            }
        };
        self.bind_val(result, res, out);
        Ok(())
    }

    fn emit_value_bitcast(
        &mut self,
        src: naga::Handle<naga::Expression>,
        src_ty: TypeId,
        dst_ty: TypeId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let st = self.air.get_type(src_ty)?.clone();
        let dt = self.air.get_type(dst_ty)?.clone();
        if st == dt {
            return Ok(src);
        }
        match (&st, &dt) {
            (AirType::Int(32), AirType::Float) => Ok(self.bitcast_kind(src, naga::ScalarKind::Float, out)),
            (AirType::Float, AirType::Int(32)) => Ok(self.bitcast_kind(src, naga::ScalarKind::Uint, out)),
            (AirType::Int(16), AirType::Half) => {
                // Emulated f16 via `unpack2x16float(u32_bits).x`.
                let unpacked = self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Unpack2x16float,
                        arg: src,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    },
                );
                Ok(self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: unpacked,
                        index: 0,
                    },
                ))
            }
            (AirType::Half, AirType::Int(16)) => {
                let z = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)));
                let v2 = self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: self.ty_vec2_f32,
                        components: vec![src, z],
                    },
                );
                let packed = self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Pack2x16float,
                        arg: v2,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    },
                );
                let mask = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0xFFFF)));
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: packed,
                        right: mask,
                    },
                ))
            }
            (AirType::Int(32), AirType::Vector { elem, len: 2 })
                if matches!(self.air.get_type(*elem)?, AirType::Half) =>
            {
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Unpack2x16float,
                        arg: src,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    },
                ))
            }
            (AirType::Vector { elem, len: 2 }, AirType::Int(32))
                if matches!(self.air.get_type(*elem)?, AirType::Half) =>
            {
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Pack2x16float,
                        arg: src,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    },
                ))
            }
            (AirType::Vector { elem: se, len: sl }, AirType::Vector { elem: de, len: dl })
                if sl == dl =>
            {
                match (self.air.get_type(*se)?, self.air.get_type(*de)?) {
                    (AirType::Int(32), AirType::Float) => {
                        Ok(self.bitcast_kind(src, naga::ScalarKind::Float, out))
                    }
                    (AirType::Float, AirType::Int(32)) => {
                        Ok(self.bitcast_kind(src, naga::ScalarKind::Uint, out))
                    }
                    _ => {
                        let s_nty = self.lower_value_type(src_ty)?;
                        let d_nty = self.lower_value_type(dst_ty)?;
                        if s_nty == d_nty {
                            Ok(src)
                        } else {
                            Err(AirError::Lower(format!(
                                "unsupported vector bitcast from {st:?} to {dt:?}"
                            )))
                        }
                    }
                }
            }
            _ => {
                // Fallback when Naga lowered types already match.
                let s_nty = self.lower_value_type(src_ty)?;
                let d_nty = self.lower_value_type(dst_ty)?;
                if s_nty == d_nty {
                    Ok(src)
                } else {
                    Err(AirError::Lower(format!(
                        "unsupported bitcast from {st:?} to {dt:?}"
                    )))
                }
            }
        }
    }

    fn emit_call(
        &mut self,
        result: Option<ValueId>,
        ret_ty: TypeId,
        callee: ValueId,
        args: &[ValueId],
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        let name = self
            .callee_name(callee)
            .ok_or_else(|| AirError::Lower("indirect function calls are not supported".to_string()))?
            .to_string();

        // No-op metadata / lifetime / debug intrinsics.
        if name.starts_with("llvm.lifetime.")
            || name.starts_with("llvm.dbg.")
            || name.starts_with("llvm.invariant.")
            || name == "llvm.assume"
            || name == "air.assume"
        {
            return Ok(());
        }
        if name.starts_with("llvm.expect.") {
            if let (Some(r), Some(&a0)) = (result, args.first()) {
                let v = self.eval_value(a0, out)?;
                self.bind_val(r, v, out);
            }
            return Ok(());
        }

        // Barriers.
        if name == "air.wg.barrier" || name.starts_with("air.wg.barrier.") {
            if self.in_state_machine {
                return Err(AirError::Lower(
                    "workgroup barrier inside irreducible control flow is unsupported".to_string(),
                ));
            }
            let barrier = match args.first().and_then(|&a| self.const_u32(a)) {
                Some(flags) => {
                    let mut b = naga::Barrier::WORK_GROUP;
                    if (flags & 1) != 0 {
                        b |= naga::Barrier::STORAGE;
                    }
                    b
                }
                None => naga::Barrier::WORK_GROUP | naga::Barrier::STORAGE,
            };
            out.push(
                naga::Statement::ControlBarrier(barrier),
                naga::Span::UNDEFINED,
            );
            return Ok(());
        }
        if name.starts_with("air.simdgroup.barrier") {
            if self.in_state_machine {
                return Err(AirError::Lower(
                    "simdgroup barrier inside irreducible control flow is unsupported".to_string(),
                ));
            }
            self.used_capabilities |= naga::valid::Capabilities::SUBGROUP_BARRIER;
            out.push(
                naga::Statement::ControlBarrier(naga::Barrier::SUB_GROUP),
                naga::Span::UNDEFINED,
            );
            return Ok(());
        }

        // Memory copy / fill intrinsics.
        if name.starts_with("llvm.memset.") && args.len() >= 3 {
            let dst = self.eval_ptr(args[0], out)?;
            let byte_val = self.eval_value(args[1], out)?;
            let len = self.const_u32(args[2]).ok_or_else(|| {
                AirError::Lower("dynamic-length llvm.memset is unsupported".to_string())
            })?;
            if len > MAX_MEMOP_UNROLL_BYTES {
                return Err(AirError::Lower(format!(
                    "llvm.memset length {len} exceeds {MAX_MEMOP_UNROLL_BYTES}"
                )));
            }
            // Fast 32-bit word fill when 4-byte aligned and multiple of 4.
            if let ByteOffset::Const(base_off) = dst.offset {
                if base_off % 4 == 0 && len % 4 == 0 {
                    let b = self.mask_u32_bits(byte_val, 8, out);
                    let m = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        0x0101_0101,
                    )));
                    let word = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Multiply,
                            left: b,
                            right: m,
                        },
                    );
                    for off in (0..len).step_by(4) {
                        let byte_off = base_off.checked_add(off).ok_or_else(|| {
                            AirError::Lower("llvm.memset offset overflow".to_string())
                        })?;
                        self.store_u32_word(dst.base, ByteOffset::Const(byte_off), word, out)?;
                    }
                    return Ok(());
                }
            }
            for off in 0..len {
                let p = self.add_byte_offset(dst, ByteOffset::Const(off), out);
                self.store_u8(p, byte_val, out)?;
            }
            return Ok(());
        }
        if (name.starts_with("llvm.memcpy.") || name.starts_with("llvm.memmove."))
            && args.len() >= 3
        {
            let is_memmove = name.starts_with("llvm.memmove.");
            let dst = self.eval_ptr(args[0], out)?;
            let src = self.eval_ptr(args[1], out)?;
            let len = self.const_u32(args[2]).ok_or_else(|| {
                AirError::Lower("dynamic-length llvm.memcpy/memmove is unsupported".to_string())
            })?;
            if len > MAX_MEMOP_UNROLL_BYTES {
                return Err(AirError::Lower(format!(
                    "llvm.memcpy/memmove length {len} exceeds {MAX_MEMOP_UNROLL_BYTES}"
                )));
            }
            let both_aligned4 = matches!(src.offset, ByteOffset::Const(s) if s % 4 == 0)
                && matches!(dst.offset, ByteOffset::Const(d) if d % 4 == 0);
            if is_memmove {
                // Buffer all bytes before writing back so overlapping src/dst never corrupts data.
                let mut bytes = Vec::with_capacity(len as usize);
                for bi in 0..len {
                    let sp = self.add_byte_offset(src, ByteOffset::Const(bi), out);
                    bytes.push(self.load_u8(sp, out)?);
                }
                for (bi, b) in bytes.into_iter().enumerate() {
                    let dp = self.add_byte_offset(dst, ByteOffset::Const(bi as u32), out);
                    self.store_u8(dp, b, out)?;
                }
            } else if both_aligned4 {
                let words = len / 4;
                for wi in 0..words {
                    let off = ByteOffset::Const(wi * 4);
                    let sp = self.add_byte_offset(src, off, out);
                    let dp = self.add_byte_offset(dst, off, out);
                    let w = self.load_u32_word(sp.base, sp.offset, out)?;
                    self.store_u32_word(dp.base, dp.offset, w, out)?;
                }
                for bi in (words * 4)..len {
                    let off = ByteOffset::Const(bi);
                    let sp = self.add_byte_offset(src, off, out);
                    let dp = self.add_byte_offset(dst, off, out);
                    let b = self.load_u8(sp, out)?;
                    self.store_u8(dp, b, out)?;
                }
            } else {
                for bi in 0..len {
                    let off = ByteOffset::Const(bi);
                    let sp = self.add_byte_offset(src, off, out);
                    let dp = self.add_byte_offset(dst, off, out);
                    let b = self.load_u8(sp, out)?;
                    self.store_u8(dp, b, out)?;
                }
            }
            return Ok(());
        }

        // Apple AIR atomic intrinsics: `air.atomic.global.<op>.*` / `air.atomic.local.<op>.*`.
        if name.starts_with("air.atomic.") && !args.is_empty() {
            let pinfo = self.eval_ptr(args[0], out)?;
            let op_part = name
                .split('.')
                .nth(3)
                .unwrap_or("");
            if op_part == "load" {
                let v = self.load_u32_word(pinfo.base, pinfo.offset, out)?;
                if let Some(r) = result {
                    self.bind_val(r, v, out);
                }
                return Ok(());
            } else if op_part == "store" && args.len() >= 2 {
                let v = self.eval_value(args[1], out)?;
                self.store_u32_word(pinfo.base, pinfo.offset, v, out)?;
                return Ok(());
            } else if args.len() >= 2 {
                let rmw_op = match op_part {
                    "add" => AtomicRmwOp::Add,
                    "sub" => AtomicRmwOp::Sub,
                    "and" => AtomicRmwOp::And,
                    "or" => AtomicRmwOp::Or,
                    "xor" => AtomicRmwOp::Xor,
                    "xchg" => AtomicRmwOp::Xchg,
                    "min" => AtomicRmwOp::UMin,
                    "max" => AtomicRmwOp::UMax,
                    _ => {
                        return Err(AirError::Lower(format!(
                            "unsupported atomic intrinsic '{name}'"
                        )));
                    }
                };
                let v = self.eval_value(args[1], out)?;
                let old = self.emit_atomic_rmw(pinfo, rmw_op, v, out)?;
                if let Some(r) = result {
                    self.bind_val(r, old, out);
                }
                return Ok(());
            }
        }

        // Apple AIR explicit convert intrinsics: `air.convert.<dk>.<dt>.<sk>.<st>[.sat][.rt*]`.
        if name.starts_with("air.convert.") && !args.is_empty() {
            let parts: Vec<&str> = name.split('.').collect();
            if parts.len() >= 6 {
                let dst_k = parts[2];
                let src_k = parts[4];
                let src = self.eval_value(args[0], out)?;
                let src_ty = self.air.resolve_value(self.func, args[0])?.ty;
                let v = match (dst_k, src_k) {
                    ("f", "u") => {
                        let m = self.mask_narrow_uint(src, src_ty, out)?;
                        self.emit_expr(
                            out,
                            naga::Expression::As {
                                expr: m,
                                kind: naga::ScalarKind::Float,
                                convert: Some(4),
                            },
                        )
                    }
                    ("f", "s") => {
                        let s = self.as_signed(src, src_ty, out)?;
                        self.emit_expr(
                            out,
                            naga::Expression::As {
                                expr: s,
                                kind: naga::ScalarKind::Float,
                                convert: Some(4),
                            },
                        )
                    }
                    ("f", "f") => src,
                    ("u", "f") => {
                        let u = self.emit_expr(
                            out,
                            naga::Expression::As {
                                expr: src,
                                kind: naga::ScalarKind::Uint,
                                convert: Some(4),
                            },
                        );
                        self.mask_narrow_uint(u, ret_ty, out)?
                    }
                    ("s", "f") => {
                        let s = self.emit_expr(
                            out,
                            naga::Expression::As {
                                expr: src,
                                kind: naga::ScalarKind::Sint,
                                convert: Some(4),
                            },
                        );
                        let u = self.bitcast_kind(s, naga::ScalarKind::Uint, out);
                        self.mask_narrow_uint(u, ret_ty, out)?
                    }
                    ("s", "s") | ("u", "s") => {
                        let s = self.as_signed(src, src_ty, out)?;
                        let u = self.bitcast_kind(s, naga::ScalarKind::Uint, out);
                        self.mask_narrow_uint(u, ret_ty, out)?
                    }
                    _ => {
                        let m = self.mask_narrow_uint(src, src_ty, out)?;
                        self.mask_narrow_uint(m, ret_ty, out)?
                    }
                };
                if let Some(r) = result {
                    self.bind_val(r, v, out);
                }
                return Ok(());
            }
        }

        // Apple AIR subgroup / SIMD-group collective & shuffle intrinsics (`air.simd_*`).
        if name.starts_with("air.simd_") && !args.is_empty() {
            if self.in_state_machine {
                return Err(AirError::Lower(
                    "subgroup operation inside irreducible control flow is unsupported".to_string(),
                ));
            }
            if let Some(val) = self.try_emit_subgroup_intrinsic(&name, ret_ty, args, out)? {
                if let Some(r) = result {
                    self.bind_val(r, val, out);
                }
                return Ok(());
            }
        }

        // Standard math & bit intrinsics (`air.*` and `llvm.*`).
        if let Some(val) = self.try_emit_math_intrinsic(&name, ret_ty, args, out)? {
            if let Some(r) = result {
                self.bind_val(r, val, out);
            }
            return Ok(());
        }

        Err(AirError::Lower(format!("unsupported intrinsic/call '{name}'")))
    }

    fn try_emit_math_intrinsic(
        &mut self,
        name: &str,
        ret_ty: TypeId,
        args: &[ValueId],
        out: &mut naga::Block,
    ) -> Result<Option<naga::Handle<naga::Expression>>, AirError> {
        // Normalize prefix: strip `air.fast_`, `air.`, `llvm.`.
        let stem = if let Some(s) = name.strip_prefix("air.fast_") {
            s
        } else if let Some(s) = name.strip_prefix("air.") {
            s
        } else if let Some(s) = name.strip_prefix("llvm.") {
            s
        } else {
            return Ok(None);
        };
        let base = stem.split('.').next().unwrap_or("");

        // Special-case signed integer math intrinsics (`abs.s`, `sign.s`, `smin`/`smax`, `clamp.s`).
        let is_signed_unary =
            (base == "abs" && (stem.starts_with("abs.s.") || name.starts_with("llvm.abs.")))
                || stem.starts_with("sign.s.");
        let is_signed_binary =
            base == "smin" || base == "smax" || stem.starts_with("min.s.") || stem.starts_with("max.s.");
        let is_signed_clamp = stem.starts_with("clamp.s.");
        if is_signed_unary || is_signed_binary || is_signed_clamp {
            let needed = if is_signed_clamp {
                3
            } else if is_signed_binary {
                2
            } else {
                1
            };
            if args.len() < needed {
                return Err(AirError::Lower(format!(
                    "intrinsic '{name}' expected {needed} arguments, got {}",
                    args.len()
                )));
            }
            let a0 = self.eval_value(args[0], out)?;
            let s0 = self.as_signed(a0, ret_ty, out)?;
            let sv = if is_signed_unary {
                let fun = if base == "sign" {
                    naga::MathFunction::Sign
                } else {
                    naga::MathFunction::Abs
                };
                self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun,
                        arg: s0,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    },
                )
            } else if is_signed_binary {
                let a1 = self.eval_value(args[1], out)?;
                let s1 = self.as_signed(a1, ret_ty, out)?;
                let fun = if base == "smin" || stem.starts_with("min.s.") {
                    naga::MathFunction::Min
                } else {
                    naga::MathFunction::Max
                };
                self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun,
                        arg: s0,
                        arg1: Some(s1),
                        arg2: None,
                        arg3: None,
                    },
                )
            } else {
                let a1 = self.eval_value(args[1], out)?;
                let a2 = self.eval_value(args[2], out)?;
                let s1 = self.as_signed(a1, ret_ty, out)?;
                let s2 = self.as_signed(a2, ret_ty, out)?;
                self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Clamp,
                        arg: s0,
                        arg1: Some(s1),
                        arg2: Some(s2),
                        arg3: None,
                    },
                )
            };
            let u = self.bitcast_kind(sv, naga::ScalarKind::Uint, out);
            return Ok(Some(self.mask_narrow_uint(u, ret_ty, out)?));
        }

        // `copysign(mag, sgn)` -> `(bits(mag) & 0x7FFF_FFFFu) | (bits(sgn) & 0x8000_0000u)`
        if base == "copysign" && args.len() >= 2 {
            let a0 = self.eval_value(args[0], out)?;
            let a1 = self.eval_value(args[1], out)?;
            let b0 = self.bitcast_kind(a0, naga::ScalarKind::Uint, out);
            let b1 = self.bitcast_kind(a1, naga::ScalarKind::Uint, out);
            let m_mag = self.splat_u32_like(ret_ty, 0x7FFF_FFFF, out)?;
            let m_sgn = self.splat_u32_like(ret_ty, 0x8000_0000, out)?;
            let p0 = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: b0,
                    right: m_mag,
                },
            );
            let p1 = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: b1,
                    right: m_sgn,
                },
            );
            let comb = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::InclusiveOr,
                    left: p0,
                    right: p1,
                },
            );
            return Ok(Some(self.bitcast_kind(comb, naga::ScalarKind::Float, out)));
        }

        // `llvm.fshl` / `llvm.fshr` (funnel shift)
        if (base == "fshl" || base == "fshr") && args.len() >= 3 {
            let a = self.eval_value(args[0], out)?;
            let b = self.eval_value(args[1], out)?;
            let sh = self.eval_value(args[2], out)?;
            let mask31 = self.splat_u32_like(ret_ty, 31, out)?;
            let sh_m = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: sh,
                    right: mask31,
                },
            );
            let c32 = self.splat_u32_like(ret_ty, 32, out)?;
            let inv = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Subtract,
                    left: c32,
                    right: sh_m,
                },
            );
            let inv_m = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: inv,
                    right: mask31,
                },
            );
            let zero = self.splat_u32_like(ret_ty, 0, out)?;
            let is_zero = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Equal,
                    left: sh_m,
                    right: zero,
                },
            );
            let shifted = if base == "fshl" {
                let p1 = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: a,
                        right: sh_m,
                    },
                );
                let p2 = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: b,
                        right: inv_m,
                    },
                );
                let combined = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: p1,
                        right: p2,
                    },
                );
                self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: is_zero,
                        accept: a,
                        reject: combined,
                    },
                )
            } else {
                let p1 = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: b,
                        right: sh_m,
                    },
                );
                let p2 = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: a,
                        right: inv_m,
                    },
                );
                let combined = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: p1,
                        right: p2,
                    },
                );
                self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: is_zero,
                        accept: b,
                        reject: combined,
                    },
                )
            };
            return Ok(Some(shifted));
        }

        // `air.is_nan` / `air.is_inf`
        if base == "isnan" && !args.is_empty() {
            let a0 = self.eval_value(args[0], out)?;
            return Ok(Some(self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::NotEqual,
                    left: a0,
                    right: a0,
                },
            )));
        }

        // Direct Naga MathFunction table.
        let (fun, arity): (naga::MathFunction, usize) = match base {
            "fabs" | "abs" => (naga::MathFunction::Abs, 1),
            "sqrt" => (naga::MathFunction::Sqrt, 1),
            "rsqrt" => (naga::MathFunction::InverseSqrt, 1),
            "exp" => (naga::MathFunction::Exp, 1),
            "exp2" => (naga::MathFunction::Exp2, 1),
            "log" => (naga::MathFunction::Log, 1),
            "log2" => (naga::MathFunction::Log2, 1),
            "sin" => (naga::MathFunction::Sin, 1),
            "cos" => (naga::MathFunction::Cos, 1),
            "tan" => (naga::MathFunction::Tan, 1),
            "sinh" => (naga::MathFunction::Sinh, 1),
            "cosh" => (naga::MathFunction::Cosh, 1),
            "tanh" => (naga::MathFunction::Tanh, 1),
            "asin" => (naga::MathFunction::Asin, 1),
            "acos" => (naga::MathFunction::Acos, 1),
            "atan" => (naga::MathFunction::Atan, 1),
            "asinh" => (naga::MathFunction::Asinh, 1),
            "acosh" => (naga::MathFunction::Acosh, 1),
            "atanh" => (naga::MathFunction::Atanh, 1),
            "floor" => (naga::MathFunction::Floor, 1),
            "ceil" => (naga::MathFunction::Ceil, 1),
            "trunc" => (naga::MathFunction::Trunc, 1),
            "rint" | "round" | "roundeven" => (naga::MathFunction::Round, 1),
            "fract" => (naga::MathFunction::Fract, 1),
            "saturate" => (naga::MathFunction::Saturate, 1),
            "sign" => (naga::MathFunction::Sign, 1),
            "length" => (naga::MathFunction::Length, 1),
            "normalize" => (naga::MathFunction::Normalize, 1),
            "ctz" | "cttz" => (naga::MathFunction::CountTrailingZeros, 1),
            "clz" | "ctlz" => (naga::MathFunction::CountLeadingZeros, 1),
            "popcount" | "ctpop" => (naga::MathFunction::CountOneBits, 1),
            "reverse_bits" | "bitreverse" => (naga::MathFunction::ReverseBits, 1),

            "fmin" | "minnum" | "minimum" | "umin" | "min" => (naga::MathFunction::Min, 2),
            "fmax" | "maxnum" | "maximum" | "umax" | "max" => (naga::MathFunction::Max, 2),
            "pow" | "powr" => (naga::MathFunction::Pow, 2),
            "atan2" => (naga::MathFunction::Atan2, 2),
            "dot" => (naga::MathFunction::Dot, 2),
            "distance" => (naga::MathFunction::Distance, 2),
            "cross" => (naga::MathFunction::Cross, 2),
            "step" => (naga::MathFunction::Step, 2),

            "fma" | "fmuladd" => (naga::MathFunction::Fma, 3),
            "fclamp" | "clamp" => (naga::MathFunction::Clamp, 3),
            "mix" => (naga::MathFunction::Mix, 3),
            "smoothstep" => (naga::MathFunction::SmoothStep, 3),
            _ => return Ok(None),
        };

        if args.len() < arity {
            return Err(AirError::Lower(format!(
                "intrinsic '{name}' expected {arity} arguments, got {}",
                args.len()
            )));
        }
        let a0 = self.eval_value(args[0], out)?;
        let a1 = if arity >= 2 {
            Some(self.eval_value(args[1], out)?)
        } else {
            None
        };
        let a2 = if arity >= 3 {
            Some(self.eval_value(args[2], out)?)
        } else {
            None
        };
        let res = self.emit_expr(
            out,
            naga::Expression::Math {
                fun,
                arg: a0,
                arg1: a1,
                arg2: a2,
                arg3: None,
            },
        );
        Ok(Some(res))
    }

    fn try_emit_subgroup_intrinsic(
        &mut self,
        name: &str,
        ret_ty: TypeId,
        args: &[ValueId],
        out: &mut naga::Block,
    ) -> Result<Option<naga::Handle<naga::Expression>>, AirError> {
        let stem = name.strip_prefix("air.simd_").unwrap_or("");
        let base = stem.split('.').next().unwrap_or("");
        let nty = self.lower_value_type(ret_ty)?;

        // Collective reductions & scans.
        let collective = match base {
            "sum" => Some((
                naga::SubgroupOperation::Add,
                naga::CollectiveOperation::Reduce,
            )),
            "product" => Some((
                naga::SubgroupOperation::Mul,
                naga::CollectiveOperation::Reduce,
            )),
            "min" => Some((
                naga::SubgroupOperation::Min,
                naga::CollectiveOperation::Reduce,
            )),
            "max" => Some((
                naga::SubgroupOperation::Max,
                naga::CollectiveOperation::Reduce,
            )),
            "and" => Some((
                naga::SubgroupOperation::And,
                naga::CollectiveOperation::Reduce,
            )),
            "or" => Some((
                naga::SubgroupOperation::Or,
                naga::CollectiveOperation::Reduce,
            )),
            "xor" => Some((
                naga::SubgroupOperation::Xor,
                naga::CollectiveOperation::Reduce,
            )),
            "all" => Some((
                naga::SubgroupOperation::All,
                naga::CollectiveOperation::Reduce,
            )),
            "any" => Some((
                naga::SubgroupOperation::Any,
                naga::CollectiveOperation::Reduce,
            )),
            "prefix_inclusive_sum" => Some((
                naga::SubgroupOperation::Add,
                naga::CollectiveOperation::InclusiveScan,
            )),
            "prefix_exclusive_sum" => Some((
                naga::SubgroupOperation::Add,
                naga::CollectiveOperation::ExclusiveScan,
            )),
            "prefix_inclusive_product" => Some((
                naga::SubgroupOperation::Mul,
                naga::CollectiveOperation::InclusiveScan,
            )),
            "prefix_exclusive_product" => Some((
                naga::SubgroupOperation::Mul,
                naga::CollectiveOperation::ExclusiveScan,
            )),
            _ => None,
        };
        if let Some((op, collective_op)) = collective {
            self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
            let raw_arg = self.eval_value(args[0], out)?;
            let signed_minmax =
                matches!(base, "min" | "max") && stem.contains(".s.");
            if signed_minmax {
                let s_arg = self.as_signed(raw_arg, ret_ty, out)?;
                let s_ty = self.signed_naga_type_like(ret_ty)?;
                let res = self.add_pre_emit(naga::Expression::SubgroupOperationResult { ty: s_ty });
                out.push(
                    naga::Statement::SubgroupCollectiveOperation {
                        op,
                        collective_op,
                        argument: s_arg,
                        result: res,
                    },
                    naga::Span::UNDEFINED,
                );
                let u = self.bitcast_kind(res, naga::ScalarKind::Uint, out);
                return Ok(Some(self.mask_narrow_uint(u, ret_ty, out)?));
            }
            let res = self.add_pre_emit(naga::Expression::SubgroupOperationResult { ty: nty });
            out.push(
                naga::Statement::SubgroupCollectiveOperation {
                    op,
                    collective_op,
                    argument: raw_arg,
                    result: res,
                },
                naga::Span::UNDEFINED,
            );
            return Ok(Some(res));
        }

        // Subgroup shuffles & broadcasts.
        let mode = match base {
            "broadcast_first" => Some(naga::GatherMode::BroadcastFirst),
            "broadcast" if args.len() >= 2 => {
                let idx = self.eval_value(args[1], out)?;
                Some(naga::GatherMode::Broadcast(idx))
            }
            "shuffle" if args.len() >= 2 => {
                let idx = self.eval_value(args[1], out)?;
                Some(naga::GatherMode::Shuffle(idx))
            }
            "shuffle_xor" if args.len() >= 2 => {
                let idx = self.eval_value(args[1], out)?;
                Some(naga::GatherMode::ShuffleXor(idx))
            }
            "shuffle_down" if args.len() >= 2 => {
                let idx = self.eval_value(args[1], out)?;
                Some(naga::GatherMode::ShuffleDown(idx))
            }
            "shuffle_up" if args.len() >= 2 => {
                let idx = self.eval_value(args[1], out)?;
                Some(naga::GatherMode::ShuffleUp(idx))
            }
            _ => None,
        };
        if let Some(m) = mode {
            self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
            let argument = self.eval_value(args[0], out)?;
            let res = self.add_pre_emit(naga::Expression::SubgroupOperationResult { ty: nty });
            out.push(
                naga::Statement::SubgroupGather {
                    mode: m,
                    argument,
                    result: res,
                },
                naga::Span::UNDEFINED,
            );
            return Ok(Some(res));
        }
        Ok(None)
    }

    fn emit_atomic_rmw(
        &mut self,
        pinfo: PtrInfo,
        op: AtomicRmwOp,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let word_ptr = self.word_ptr_expr(pinfo.base, pinfo.offset, out)?;
        let afun = match op {
            AtomicRmwOp::Add => naga::AtomicFunction::Add,
            AtomicRmwOp::Sub => naga::AtomicFunction::Subtract,
            AtomicRmwOp::And => naga::AtomicFunction::And,
            AtomicRmwOp::Or => naga::AtomicFunction::InclusiveOr,
            AtomicRmwOp::Xor => naga::AtomicFunction::ExclusiveOr,
            AtomicRmwOp::Min | AtomicRmwOp::UMin => naga::AtomicFunction::Min,
            AtomicRmwOp::Max | AtomicRmwOp::UMax => naga::AtomicFunction::Max,
            AtomicRmwOp::Xchg => naga::AtomicFunction::Exchange { compare: None },
        };
        let res = self.add_pre_emit(naga::Expression::AtomicResult {
            ty: self.ty_u32,
            comparison: false,
        });
        out.push(
            naga::Statement::Atomic {
                pointer: word_ptr,
                fun: afun,
                value: val,
                result: Some(res),
            },
            naga::Span::UNDEFINED,
        );
        Ok(res)
    }

    // -----------------------------------------------------------------------
    // Pointer GEP & Memory Load/Store helpers
    // -----------------------------------------------------------------------

    fn try_const_gep_delta(
        &self,
        base_id: ValueId,
        source_elem_ty: Option<TypeId>,
        indices: &[ValueId],
    ) -> Option<u32> {
        if indices.is_empty() {
            return Some(0);
        }
        let mut cur_ty = match source_elem_ty {
            Some(t) => t,
            None => {
                let bv = self.air.resolve_value(self.func, base_id).ok()?;
                match self.air.get_type(bv.ty).ok()? {
                    AirType::Pointer {
                        pointee: Some(pt), ..
                    } => *pt,
                    _ => return None,
                }
            }
        };
        let mut acc: i64 = 0;
        for (step, &idx_val) in indices.iter().enumerate() {
            if step == 0 {
                let (stride, _) = self.air.type_layout(cur_ty, 0).ok()?;
                let cidx = self.const_i64(idx_val)?;
                acc = acc.wrapping_add(cidx.wrapping_mul(stride as i64));
            } else {
                match self.air.get_type(cur_ty).ok()? {
                    AirType::Struct { .. } => {
                        let field_idx = self.const_u32(idx_val)?;
                        let (foff, fty) = self.air.struct_field_offset(cur_ty, field_idx).ok()?;
                        acc = acc.wrapping_add(foff as i64);
                        cur_ty = fty;
                    }
                    AirType::Array { elem, .. } | AirType::Vector { elem, .. } => {
                        let elem = *elem;
                        let (stride, _) = self.air.type_layout(elem, 0).ok()?;
                        let cidx = self.const_i64(idx_val)?;
                        acc = acc.wrapping_add(cidx.wrapping_mul(stride as i64));
                        cur_ty = elem;
                    }
                    _ => return None,
                }
            }
        }
        Some(acc as u32)
    }

    fn compute_gep(
        &mut self,
        base_id: ValueId,
        source_elem_ty: Option<TypeId>,
        indices: &[ValueId],
        out: &mut naga::Block,
        depth: u32,
    ) -> Result<PtrInfo, AirError> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(AirError::Lower(
                "GEP recursion depth limit exceeded".to_string(),
            ));
        }
        let base_ptr = self.eval_ptr_inner(base_id, out, depth + 1)?;
        if indices.is_empty() {
            return Ok(base_ptr);
        }

        let mut cur_ty = match source_elem_ty {
            Some(t) => t,
            None => {
                let bv = self.air.resolve_value(self.func, base_id)?;
                match self.air.get_type(bv.ty)? {
                    AirType::Pointer {
                        pointee: Some(pt), ..
                    } => *pt,
                    _ => {
                        return Err(AirError::Lower(
                            "opaque pointer GEP missing source element type".to_string(),
                        ));
                    }
                }
            }
        };

        let mut acc_const: i64 = 0;
        let mut acc_dyn: Option<naga::Handle<naga::Expression>> = None;
        let mut all_word_aligned = match base_ptr.offset {
            ByteOffset::Const(c) => (c & 3) == 0,
            ByteOffset::WordDynamic(_) => true,
            ByteOffset::Dynamic(_) => false,
        };
        if all_word_aligned {
            let mut probe_ty = cur_ty;
            for (step, &idx_val) in indices.iter().enumerate() {
                if step == 0 {
                    let (stride, _) = self.air.type_layout(probe_ty, 0)?;
                    if self.const_i64(idx_val).is_none() && (stride & 3) != 0 {
                        all_word_aligned = false;
                        break;
                    }
                    if let Some(cidx) = self.const_i64(idx_val) {
                        if (cidx.wrapping_mul(stride as i64) & 3) != 0 {
                            all_word_aligned = false;
                            break;
                        }
                    }
                } else {
                    match self.air.get_type(probe_ty)? {
                        AirType::Struct { .. } => {
                            let Some(field_idx) = self.const_u32(idx_val) else {
                                all_word_aligned = false;
                                break;
                            };
                            let (foff, fty) = self.air.struct_field_offset(probe_ty, field_idx)?;
                            if (foff & 3) != 0 {
                                all_word_aligned = false;
                                break;
                            }
                            probe_ty = fty;
                        }
                        AirType::Array { elem, .. } | AirType::Vector { elem, .. } => {
                            let elem = *elem;
                            let (stride, _) = self.air.type_layout(elem, 0)?;
                            if self.const_i64(idx_val).is_none() && (stride & 3) != 0 {
                                all_word_aligned = false;
                                break;
                            }
                            if let Some(cidx) = self.const_i64(idx_val) {
                                if (cidx.wrapping_mul(stride as i64) & 3) != 0 {
                                    all_word_aligned = false;
                                    break;
                                }
                            }
                            probe_ty = elem;
                        }
                        _ => {
                            all_word_aligned = false;
                            break;
                        }
                    }
                }
            }
        }

        let scale_step = |this: &mut Self,
                          idx_u32: naga::Handle<naga::Expression>,
                          factor: u32,
                          out: &mut naga::Block|
         -> naga::Handle<naga::Expression> {
            if factor == 1 {
                idx_u32
            } else if factor.is_power_of_two() {
                let sh = this.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                    factor.trailing_zeros(),
                )));
                this.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: idx_u32,
                        right: sh,
                    },
                )
            } else {
                let s_lit = this.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(factor)));
                this.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Multiply,
                        left: idx_u32,
                        right: s_lit,
                    },
                )
            }
        };

        for (step, &idx_val) in indices.iter().enumerate() {
            if step == 0 {
                let (stride, _) = self.air.type_layout(cur_ty, 0)?;
                if let Some(cidx) = self.const_i64(idx_val) {
                    acc_const = acc_const.wrapping_add(cidx.wrapping_mul(stride as i64));
                } else if stride != 0 {
                    let idx_u32 = self.eval_value(idx_val, out)?;
                    let factor = if all_word_aligned { stride >> 2 } else { stride };
                    let term = scale_step(self, idx_u32, factor, out);
                    acc_dyn = Some(match acc_dyn {
                        None => term,
                        Some(prev) => self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Add,
                                left: prev,
                                right: term,
                            },
                        ),
                    });
                }
            } else {
                match self.air.get_type(cur_ty)?.clone() {
                    AirType::Struct { .. } => {
                        let field_idx = self.const_u32(idx_val).ok_or_else(|| {
                            AirError::Lower("struct GEP index must be constant".to_string())
                        })?;
                        let (foff, fty) = self.air.struct_field_offset(cur_ty, field_idx)?;
                        acc_const = acc_const.wrapping_add(foff as i64);
                        cur_ty = fty;
                    }
                    AirType::Array { elem, .. } | AirType::Vector { elem, .. } => {
                        let (stride, _) = self.air.type_layout(elem, 0)?;
                        if let Some(cidx) = self.const_i64(idx_val) {
                            acc_const = acc_const.wrapping_add(cidx.wrapping_mul(stride as i64));
                        } else if stride != 0 {
                            let idx_u32 = self.eval_value(idx_val, out)?;
                            let factor = if all_word_aligned { stride >> 2 } else { stride };
                            let term = scale_step(self, idx_u32, factor, out);
                            acc_dyn = Some(match acc_dyn {
                                None => term,
                                Some(prev) => self.emit_expr(
                                    out,
                                    naga::Expression::Binary {
                                        op: naga::BinaryOperator::Add,
                                        left: prev,
                                        right: term,
                                    },
                                ),
                            });
                        }
                        cur_ty = elem;
                    }
                    other => {
                        return Err(AirError::Lower(format!(
                            "GEP indexing into non-aggregate type {other:?}"
                        )));
                    }
                }
            }
        }

        let delta = if all_word_aligned {
            match (acc_dyn, acc_const as u32) {
                (None, c) => ByteOffset::Const(c),
                (Some(w), 0) => ByteOffset::WordDynamic(w),
                (Some(w), c) => {
                    let cw = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(c >> 2)));
                    let sum = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: w,
                            right: cw,
                        },
                    );
                    ByteOffset::WordDynamic(sum)
                }
            }
        } else {
            match (acc_dyn, acc_const as u32) {
                (None, c) => ByteOffset::Const(c),
                (Some(d), 0) => ByteOffset::Dynamic(d),
                (Some(d), c) => {
                    let cl = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(c)));
                    let sum = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: d,
                            right: cl,
                        },
                    );
                    ByteOffset::Dynamic(sum)
                }
            }
        };
        Ok(self.add_byte_offset(base_ptr, delta, out))
    }

    fn add_byte_offset(
        &mut self,
        base: PtrInfo,
        delta: ByteOffset,
        out: &mut naga::Block,
    ) -> PtrInfo {
        let new_off = match (base.offset, delta) {
            (ByteOffset::Const(a), ByteOffset::Const(b)) => ByteOffset::Const(a.wrapping_add(b)),
            (ByteOffset::Const(0), ByteOffset::WordDynamic(w))
            | (ByteOffset::WordDynamic(w), ByteOffset::Const(0)) => ByteOffset::WordDynamic(w),
            (ByteOffset::Const(c), ByteOffset::WordDynamic(w))
            | (ByteOffset::WordDynamic(w), ByteOffset::Const(c))
                if (c & 3) == 0 =>
            {
                let cw = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(c >> 2)));
                let sum = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: w,
                        right: cw,
                    },
                );
                ByteOffset::WordDynamic(sum)
            }
            (ByteOffset::WordDynamic(a), ByteOffset::WordDynamic(b)) => {
                let sum = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: a,
                        right: b,
                    },
                );
                ByteOffset::WordDynamic(sum)
            }
            (ByteOffset::Const(0), ByteOffset::Dynamic(d))
            | (ByteOffset::Dynamic(d), ByteOffset::Const(0)) => ByteOffset::Dynamic(d),
            (ByteOffset::Const(c), ByteOffset::Dynamic(d))
            | (ByteOffset::Dynamic(d), ByteOffset::Const(c)) => {
                let cl = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(c)));
                let sum = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: d,
                        right: cl,
                    },
                );
                ByteOffset::Dynamic(sum)
            }
            (ByteOffset::Dynamic(a), ByteOffset::Dynamic(b)) => {
                let sum = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: a,
                        right: b,
                    },
                );
                ByteOffset::Dynamic(sum)
            }
            (a, b) => {
                let ab = self.offset_to_u32_expr(a, out);
                let bb = self.offset_to_u32_expr(b, out);
                let sum = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: ab,
                        right: bb,
                    },
                );
                ByteOffset::Dynamic(sum)
            }
        };
        PtrInfo {
            base: base.base,
            offset: new_off,
        }
    }

    fn eval_ptr(&mut self, val_id: ValueId, out: &mut naga::Block) -> Result<PtrInfo, AirError> {
        self.eval_ptr_inner(val_id, out, 0)
    }

    fn eval_ptr_inner(
        &mut self,
        val_id: ValueId,
        out: &mut naga::Block,
        depth: u32,
    ) -> Result<PtrInfo, AirError> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(AirError::Lower(
                "pointer evaluation recursion depth limit exceeded".to_string(),
            ));
        }
        // Check lexical pointer scopes first.
        for scope in self.ptr_scope_stack.iter().rev() {
            if let Some(&p) = scope.get(&val_id) {
                return Ok(p);
            }
        }
        if let Some(&p) = self.ptr_info.get(&val_id) {
            return Ok(p);
        }
        if let Some(&ppv) = self.ptr_phi_vars.get(&val_id) {
            let lptr = self.add_pre_emit(naga::Expression::LocalVariable(ppv.offset_var));
            let off = self.emit_expr(out, naga::Expression::Load { pointer: lptr });
            return Ok(PtrInfo {
                base: ppv.base,
                offset: ByteOffset::Dynamic(off),
            });
        }
        // Check constant GEP / constant BitCast / null pointer in module constants.
        if val_id < self.air.module_values.len() {
            match self.air.module_values[val_id].kind.clone() {
                AirValueKind::Const(AirConst::Null | AirConst::Undef | AirConst::Poison) => {
                    return Ok(PtrInfo {
                        base: PtrBase::Null,
                        offset: ByteOffset::Const(0),
                    });
                }
                AirValueKind::Const(AirConst::ConstGep {
                    source_elem_ty,
                    base,
                    indices,
                }) => {
                    return self.compute_gep(base, source_elem_ty, &indices, out, depth + 1);
                }
                AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                    return self.eval_ptr_inner(val, out, depth + 1);
                }
                _ => {}
            }
        }
        Err(AirError::Lower(format!(
            "cannot resolve pointer provenance for value {val_id}"
        )))
    }

    fn emit_mem_load(
        &mut self,
        pinfo: PtrInfo,
        ty_id: TypeId,
        out: &mut naga::Block,
        depth: u32,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(AirError::Lower(
                "aggregate load recursion depth limit exceeded".to_string(),
            ));
        }
        if self.naga_fn.expressions.len() > MAX_NAGA_EXPRS {
            return Err(AirError::Lower(
                "emitted Naga expression budget exceeded".to_string(),
            ));
        }
        // Function constant load!
        if let PtrBase::FuncConst(spec_id) = pinfo.base {
            return self.eval_func_const(spec_id, ty_id, out);
        }

        match self.air.get_type(ty_id)?.clone() {
            AirType::Int(1) => {
                let b = self.load_u8(pinfo, out)?;
                let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                let masked = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: b,
                        right: one,
                    },
                );
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::NotEqual,
                        left: masked,
                        right: zero,
                    },
                ))
            }
            AirType::Int(bits) if bits <= 8 => self.load_u8(pinfo, out),
            AirType::Int(bits) if bits <= 16 => self.load_u16(pinfo, out),
            AirType::Int(bits) if bits <= 64 => self.load_u32_word(pinfo.base, pinfo.offset, out),
            AirType::Float | AirType::Double => {
                let w = self.load_u32_word(pinfo.base, pinfo.offset, out)?;
                Ok(self.bitcast_kind(w, naga::ScalarKind::Float, out))
            }
            AirType::Half => {
                if let ByteOffset::Const(off) = pinfo.offset {
                    if off % 2 != 0 {
                        let u16_val = self.load_u16(pinfo, out)?;
                        let unpacked = self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Unpack2x16float,
                                arg: u16_val,
                                arg1: None,
                                arg2: None,
                                arg3: None,
                            },
                        );
                        return Ok(self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: unpacked,
                                index: 0,
                            },
                        ));
                    }
                }
                let aligned_off = match pinfo.offset {
                    ByteOffset::Const(off) => ByteOffset::Const(off & !3),
                    ByteOffset::WordDynamic(w) => ByteOffset::WordDynamic(w),
                    ByteOffset::Dynamic(d) => ByteOffset::Dynamic(d),
                };
                let w = self.load_u32_word(pinfo.base, aligned_off, out)?;
                let unpacked = self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Unpack2x16float,
                        arg: w,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    },
                );
                match pinfo.offset {
                    ByteOffset::Const(off) => {
                        let lane = (off >> 1) & 1;
                        Ok(self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: unpacked,
                                index: lane,
                            },
                        ))
                    }
                    ByteOffset::WordDynamic(_) => Ok(self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: unpacked,
                            index: 0,
                        },
                    )),
                    ByteOffset::Dynamic(d) => {
                        let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
                        let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                        let bit = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::And,
                                left: d,
                                right: c2,
                            },
                        );
                        let is_hi = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::NotEqual,
                                left: bit,
                                right: c0,
                            },
                        );
                        let lo = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: unpacked,
                                index: 0,
                            },
                        );
                        let hi = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: unpacked,
                                index: 1,
                            },
                        );
                        Ok(self.emit_expr(
                            out,
                            naga::Expression::Select {
                                condition: is_hi,
                                accept: hi,
                                reject: lo,
                            },
                        ))
                    }
                }
            }
            AirType::Vector { elem, len } => {
                if (len as usize) > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "vector load length {len} exceeds {MAX_UNROLLED_AGG_ELEMS}"
                    )));
                }
                // Fast path for `<2 x half>` at 4-byte aligned offset.
                if len == 2 && matches!(self.air.get_type(elem)?, AirType::Half) {
                    if let ByteOffset::Const(off) = pinfo.offset {
                        if off % 4 == 0 {
                            let w = self.load_u32_word(pinfo.base, pinfo.offset, out)?;
                            return Ok(self.emit_expr(
                                out,
                                naga::Expression::Math {
                                    fun: naga::MathFunction::Unpack2x16float,
                                    arg: w,
                                    arg1: None,
                                    arg2: None,
                                    arg3: None,
                                },
                            ));
                        }
                    }
                }
                let (es, _) = self.air.type_layout(elem, 0)?;
                let nty = self.lower_value_type(ty_id)?;
                if len == 0 {
                    return Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)));
                }
                // Hoist a single `byte_off >> 2u` before loading consecutive 4-byte lanes
                // so vec4 loads emit `buf[w], buf[w+1], buf[w+2], buf[w+3]` instead of 4 shifts.
                let base_pinfo = if es == 4 {
                    if let ByteOffset::Dynamic(d) = pinfo.offset {
                        let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
                        let w = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::ShiftRight,
                                left: d,
                                right: c2,
                            },
                        );
                        PtrInfo {
                            base: pinfo.base,
                            offset: ByteOffset::WordDynamic(w),
                        }
                    } else {
                        pinfo
                    }
                } else {
                    pinfo
                };
                let mut comps = Vec::with_capacity(len as usize);
                for i in 0..len {
                    let byte_off = i
                        .checked_mul(es)
                        .ok_or_else(|| AirError::Lower("vector load offset overflow".to_string()))?;
                    let ep = self.add_byte_offset(base_pinfo, ByteOffset::Const(byte_off), out);
                    comps.push(self.emit_mem_load(ep, elem, out, depth + 1)?);
                }
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                ))
            }
            AirType::Array { elem, len } => {
                let len32 = u32::try_from(len)
                    .map_err(|_| AirError::Lower("array load length exceeds u32".to_string()))?;
                if (len32 as usize) > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "array load length {len32} exceeds {MAX_UNROLLED_AGG_ELEMS}"
                    )));
                }
                let nty = self.lower_value_type(ty_id)?;
                if len32 == 0 {
                    return Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)));
                }
                let (es, _) = self.air.type_layout(elem, 0)?;
                let mut comps = Vec::with_capacity(len32 as usize);
                for i in 0..len32 {
                    let byte_off = i
                        .checked_mul(es)
                        .ok_or_else(|| AirError::Lower("array load offset overflow".to_string()))?;
                    let ep = self.add_byte_offset(pinfo, ByteOffset::Const(byte_off), out);
                    comps.push(self.emit_mem_load(ep, elem, out, depth + 1)?);
                }
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                ))
            }
            AirType::Struct { fields, .. } => {
                if fields.len() > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "struct load field count {} exceeds {MAX_UNROLLED_AGG_ELEMS}",
                        fields.len()
                    )));
                }
                let nty = self.lower_value_type(ty_id)?;
                if fields.is_empty() {
                    return Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)));
                }
                let offsets = self.air.struct_field_offsets(ty_id)?;
                let mut comps = Vec::with_capacity(fields.len());
                for (foff, fty) in offsets {
                    let fp = self.add_byte_offset(pinfo, ByteOffset::Const(foff), out);
                    comps.push(self.emit_mem_load(fp, fty, out, depth + 1)?);
                }
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                ))
            }
            other => Err(AirError::Lower(format!(
                "unsupported load type {other:?}"
            ))),
        }
    }

    fn emit_mem_store(
        &mut self,
        pinfo: PtrInfo,
        ty_id: TypeId,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
        depth: u32,
    ) -> Result<(), AirError> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(AirError::Lower(
                "aggregate store recursion depth limit exceeded".to_string(),
            ));
        }
        if self.naga_fn.expressions.len() > MAX_NAGA_EXPRS {
            return Err(AirError::Lower(
                "emitted Naga expression budget exceeded".to_string(),
            ));
        }
        match self.air.get_type(ty_id)?.clone() {
            AirType::Int(1) => {
                let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                let b = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: val,
                        accept: one,
                        reject: zero,
                    },
                );
                self.store_u8(pinfo, b, out)
            }
            AirType::Int(bits) if bits <= 8 => self.store_u8(pinfo, val, out),
            AirType::Int(bits) if bits <= 16 => self.store_u16(pinfo, val, out),
            AirType::Int(bits) if bits <= 32 => {
                self.store_u32_word(pinfo.base, pinfo.offset, val, out)
            }
            AirType::Int(bits) if bits <= 64 => {
                self.store_u32_word(pinfo.base, pinfo.offset, val, out)?;
                let hi_p = self.add_byte_offset(pinfo, ByteOffset::Const(4), out);
                let z = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                self.store_u32_word(hi_p.base, hi_p.offset, z, out)
            }
            AirType::Float | AirType::Double => {
                let w = self.bitcast_kind(val, naga::ScalarKind::Uint, out);
                self.store_u32_word(pinfo.base, pinfo.offset, w, out)
            }
            AirType::Half => {
                let v2 = self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: self.ty_vec2_f32,
                        components: vec![val, val],
                    },
                );
                let packed = self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Pack2x16float,
                        arg: v2,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    },
                );
                self.store_u16(pinfo, packed, out)
            }
            AirType::Vector { elem, len } => {
                if (len as usize) > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "vector store length {len} exceeds {MAX_UNROLLED_AGG_ELEMS}"
                    )));
                }
                // Fast path for `<2 x half>` at 4-byte aligned offset.
                if len == 2 && matches!(self.air.get_type(elem)?, AirType::Half) {
                    if let ByteOffset::Const(off) = pinfo.offset {
                        if off % 4 == 0 {
                            let packed = self.emit_expr(
                                out,
                                naga::Expression::Math {
                                    fun: naga::MathFunction::Pack2x16float,
                                    arg: val,
                                    arg1: None,
                                    arg2: None,
                                    arg3: None,
                                },
                            );
                            return self.store_u32_word(pinfo.base, pinfo.offset, packed, out);
                        }
                    }
                }
                let (es, _) = self.air.type_layout(elem, 0)?;
                let base_pinfo = if es == 4 {
                    if let ByteOffset::Dynamic(d) = pinfo.offset {
                        let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
                        let w = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::ShiftRight,
                                left: d,
                                right: c2,
                            },
                        );
                        PtrInfo {
                            base: pinfo.base,
                            offset: ByteOffset::WordDynamic(w),
                        }
                    } else {
                        pinfo
                    }
                } else {
                    pinfo
                };
                for i in 0..len {
                    let lane = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex { base: val, index: i },
                    );
                    let byte_off = i
                        .checked_mul(es)
                        .ok_or_else(|| AirError::Lower("vector store offset overflow".to_string()))?;
                    let ep = self.add_byte_offset(base_pinfo, ByteOffset::Const(byte_off), out);
                    self.emit_mem_store(ep, elem, lane, out, depth + 1)?;
                }
                Ok(())
            }
            AirType::Array { elem, len } => {
                let len32 = u32::try_from(len)
                    .map_err(|_| AirError::Lower("array store length exceeds u32".to_string()))?;
                if (len32 as usize) > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "array store length {len32} exceeds {MAX_UNROLLED_AGG_ELEMS}"
                    )));
                }
                if len32 == 0 {
                    return Ok(());
                }
                let (es, _) = self.air.type_layout(elem, 0)?;
                for i in 0..len32 {
                    let item = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex { base: val, index: i },
                    );
                    let byte_off = i
                        .checked_mul(es)
                        .ok_or_else(|| AirError::Lower("array store offset overflow".to_string()))?;
                    let ep = self.add_byte_offset(pinfo, ByteOffset::Const(byte_off), out);
                    self.emit_mem_store(ep, elem, item, out, depth + 1)?;
                }
                Ok(())
            }
            AirType::Struct { fields, .. } => {
                if fields.len() > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "struct store field count {} exceeds {MAX_UNROLLED_AGG_ELEMS}",
                        fields.len()
                    )));
                }
                if fields.is_empty() {
                    return Ok(());
                }
                let offsets = self.air.struct_field_offsets(ty_id)?;
                for (i, (foff, fty)) in offsets.into_iter().enumerate() {
                    let fv = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: val,
                            index: i as u32,
                        },
                    );
                    let fp = self.add_byte_offset(pinfo, ByteOffset::Const(foff), out);
                    self.emit_mem_store(fp, fty, fv, out, depth + 1)?;
                }
                Ok(())
            }
            other => Err(AirError::Lower(format!(
                "unsupported store type {other:?}"
            ))),
        }
    }

    fn word_ptr_expr(
        &mut self,
        base: PtrBase,
        offset: ByteOffset,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let base_expr = match base {
            PtrBase::Storage { global, .. }
            | PtrBase::Workgroup { global, .. }
            | PtrBase::PrivateConst { global } => {
                self.add_pre_emit(naga::Expression::GlobalVariable(global))
            }
            PtrBase::Local { local } => self.add_pre_emit(naga::Expression::LocalVariable(local)),
            PtrBase::FuncConst(_) | PtrBase::Null => {
                return Err(AirError::Lower(
                    "invalid memory access through null/non-buffer pointer".to_string(),
                ));
            }
        };
        match offset {
            ByteOffset::Const(c) => Ok(self.emit_expr(
                out,
                naga::Expression::AccessIndex {
                    base: base_expr,
                    index: c >> 2,
                },
            )),
            ByteOffset::WordDynamic(widx) => Ok(self.emit_expr(
                out,
                naga::Expression::Access {
                    base: base_expr,
                    index: widx,
                },
            )),
            ByteOffset::Dynamic(d) => {
                let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
                let widx = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: d,
                        right: c2,
                    },
                );
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Access {
                        base: base_expr,
                        index: widx,
                    },
                ))
            }
        }
    }

    fn load_u32_word_aligned(
        &mut self,
        base: PtrBase,
        offset: ByteOffset,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let ptr = self.word_ptr_expr(base, offset, out)?;
        Ok(self.emit_expr(out, naga::Expression::Load { pointer: ptr }))
    }

    fn load_u32_word(
        &mut self,
        base: PtrBase,
        offset: ByteOffset,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let ByteOffset::Const(c) = offset {
            let rem = c & 3;
            if rem != 0 {
                let aligned = c & !3;
                let next_word = aligned
                    .checked_add(4)
                    .ok_or_else(|| AirError::Lower("unaligned u32 load offset overflow".to_string()))?;
                let w0 = self.load_u32_word_aligned(base, ByteOffset::Const(aligned), out)?;
                let w1 = self.load_u32_word_aligned(base, ByteOffset::Const(next_word), out)?;
                let shr = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(rem * 8)));
                let shl = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                    (4 - rem) * 8,
                )));
                let lo = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: w0,
                        right: shr,
                    },
                );
                let hi = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: w1,
                        right: shl,
                    },
                );
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: lo,
                        right: hi,
                    },
                ));
            }
        }
        self.load_u32_word_aligned(base, offset, out)
    }

    fn store_u32_word_aligned(
        &mut self,
        base: PtrBase,
        offset: ByteOffset,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if matches!(
            base,
            PtrBase::Storage {
                read_only: true,
                ..
            } | PtrBase::PrivateConst { .. }
        ) {
            return Err(AirError::Lower(
                "store into read-only buffer/constant".to_string(),
            ));
        }
        let ptr = self.word_ptr_expr(base, offset, out)?;
        out.push(
            naga::Statement::Store {
                pointer: ptr,
                value: val,
            },
            naga::Span::UNDEFINED,
        );
        Ok(())
    }

    fn store_u32_word(
        &mut self,
        base: PtrBase,
        offset: ByteOffset,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if let ByteOffset::Const(c) = offset {
            if (c & 3) != 0 {
                for bi in 0..4u32 {
                    let byte_off = c.checked_add(bi).ok_or_else(|| {
                        AirError::Lower("unaligned u32 store offset overflow".to_string())
                    })?;
                    let b = if bi == 0 {
                        val
                    } else {
                        let sh = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                            bi * 8,
                        )));
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::ShiftRight,
                                left: val,
                                right: sh,
                            },
                        )
                    };
                    self.store_u8(
                        PtrInfo {
                            base,
                            offset: ByteOffset::Const(byte_off),
                        },
                        b,
                        out,
                    )?;
                }
                return Ok(());
            }
        }
        self.store_u32_word_aligned(base, offset, val, out)
    }

    fn is_atomic_base(base: PtrBase) -> bool {
        matches!(
            base,
            PtrBase::Storage { atomic: true, .. } | PtrBase::Workgroup { atomic: true, .. }
        )
    }

    fn store_subword_masked(
        &mut self,
        pinfo: PtrInfo,
        val: naga::Handle<naga::Expression>,
        raw_mask: u32,
        sub_mask: u32,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if matches!(
            pinfo.base,
            PtrBase::Storage {
                read_only: true,
                ..
            } | PtrBase::PrivateConst { .. }
        ) {
            return Err(AirError::Lower(
                "store into read-only buffer/constant".to_string(),
            ));
        }
        let shift = self.byte_shift_expr(pinfo.offset, sub_mask, out);
        let mask_lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(raw_mask)));
        let smask = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftLeft,
                left: mask_lit,
                right: shift,
            },
        );
        let inv_mask = self.emit_expr(
            out,
            naga::Expression::Unary {
                op: naga::UnaryOperator::BitwiseNot,
                expr: smask,
            },
        );
        let masked_val = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: val,
                right: mask_lit,
            },
        );
        let placed = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftLeft,
                left: masked_val,
                right: shift,
            },
        );

        let aligned_off = match pinfo.offset {
            ByteOffset::Const(c) => ByteOffset::Const(c & !3),
            ByteOffset::WordDynamic(w) => ByteOffset::WordDynamic(w),
            ByteOffset::Dynamic(d) => ByteOffset::Dynamic(d),
        };
        if Self::is_atomic_base(pinfo.base) {
            // Race-free atomic CAS loop for concurrent sub-word stores into Storage/Workgroup memory.
            let word_ptr = self.word_ptr_expr(pinfo.base, aligned_off, out)?;
            let cas_ty = self.module.generate_predeclared_type(
                naga::PredeclaredType::AtomicCompareExchangeWeakResult(naga::Scalar::U32),
            );
            let mut loop_body = naga::Block::new();
            let old = self.emit_expr(&mut loop_body, naga::Expression::Load { pointer: word_ptr });
            let cleared = self.emit_expr(
                &mut loop_body,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: old,
                    right: inv_mask,
                },
            );
            let merged = self.emit_expr(
                &mut loop_body,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::InclusiveOr,
                    left: cleared,
                    right: placed,
                },
            );
            let cas_res = self.add_pre_emit(naga::Expression::AtomicResult {
                ty: cas_ty,
                comparison: true,
            });
            loop_body.push(
                naga::Statement::Atomic {
                    pointer: word_ptr,
                    fun: naga::AtomicFunction::Exchange { compare: Some(old) },
                    value: merged,
                    result: Some(cas_res),
                },
                naga::Span::UNDEFINED,
            );
            let exchanged = self.emit_expr(
                &mut loop_body,
                naga::Expression::AccessIndex {
                    base: cas_res,
                    index: 1,
                },
            );
            let mut brk = naga::Block::new();
            brk.push(naga::Statement::Break, naga::Span::UNDEFINED);
            loop_body.push(
                naga::Statement::If {
                    condition: exchanged,
                    accept: brk,
                    reject: naga::Block::new(),
                },
                naga::Span::UNDEFINED,
            );
            out.push(
                naga::Statement::Loop {
                    body: loop_body,
                    continuing: naga::Block::new(),
                    break_if: None,
                },
                naga::Span::UNDEFINED,
            );
            Ok(())
        } else {
            let old = self.load_u32_word_aligned(pinfo.base, aligned_off, out)?;
            let cleared = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: old,
                    right: inv_mask,
                },
            );
            let merged = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::InclusiveOr,
                    left: cleared,
                    right: placed,
                },
            );
            self.store_u32_word_aligned(pinfo.base, aligned_off, merged, out)
        }
    }

    fn load_u8(
        &mut self,
        pinfo: PtrInfo,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let aligned_off = match pinfo.offset {
            ByteOffset::Const(c) => ByteOffset::Const(c & !3),
            ByteOffset::WordDynamic(w) => ByteOffset::WordDynamic(w),
            ByteOffset::Dynamic(d) => ByteOffset::Dynamic(d),
        };
        let w = self.load_u32_word_aligned(pinfo.base, aligned_off, out)?;
        let shift = self.byte_shift_expr(pinfo.offset, 3, out);
        let shifted = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: w,
                right: shift,
            },
        );
        let mask = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0xFF)));
        Ok(self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: shifted,
                right: mask,
            },
        ))
    }

    fn store_u8(
        &mut self,
        pinfo: PtrInfo,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        self.store_subword_masked(pinfo, val, 0xFF, 3, out)
    }

    fn load_u16(
        &mut self,
        pinfo: PtrInfo,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let ByteOffset::Const(c) = pinfo.offset {
            if (c & 1) != 0 {
                let c1 = c.checked_add(1).ok_or_else(|| {
                    AirError::Lower("unaligned u16 load offset overflow".to_string())
                })?;
                let b0 = self.load_u8(pinfo, out)?;
                let b1 = self.load_u8(
                    PtrInfo {
                        base: pinfo.base,
                        offset: ByteOffset::Const(c1),
                    },
                    out,
                )?;
                let c8 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(8)));
                let hi = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: b1,
                        right: c8,
                    },
                );
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: b0,
                        right: hi,
                    },
                ));
            }
        }
        let aligned_off = match pinfo.offset {
            ByteOffset::Const(c) => ByteOffset::Const(c & !3),
            ByteOffset::WordDynamic(w) => ByteOffset::WordDynamic(w),
            ByteOffset::Dynamic(d) => ByteOffset::Dynamic(d),
        };
        let w = self.load_u32_word_aligned(pinfo.base, aligned_off, out)?;
        let shift = self.byte_shift_expr(pinfo.offset, 2, out);
        let shifted = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: w,
                right: shift,
            },
        );
        let mask = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0xFFFF)));
        Ok(self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: shifted,
                right: mask,
            },
        ))
    }

    fn store_u16(
        &mut self,
        pinfo: PtrInfo,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if let ByteOffset::Const(c) = pinfo.offset {
            if (c & 1) != 0 {
                let c1 = c.checked_add(1).ok_or_else(|| {
                    AirError::Lower("unaligned u16 store offset overflow".to_string())
                })?;
                self.store_u8(pinfo, val, out)?;
                let c8 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(8)));
                let hi = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: val,
                        right: c8,
                    },
                );
                return self.store_u8(
                    PtrInfo {
                        base: pinfo.base,
                        offset: ByteOffset::Const(c1),
                    },
                    hi,
                    out,
                );
            }
        }
        self.store_subword_masked(pinfo, val, 0xFFFF, 2, out)
    }

    fn byte_shift_expr(
        &mut self,
        offset: ByteOffset,
        sub_mask: u32,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        match offset {
            ByteOffset::Const(c) => self.add_pre_emit(naga::Expression::Literal(
                naga::Literal::U32((c & sub_mask) << 3),
            )),
            ByteOffset::WordDynamic(_) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)))
            }
            ByteOffset::Dynamic(d) => {
                let m = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(sub_mask)));
                let rem = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: d,
                        right: m,
                    },
                );
                let c3 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(3)));
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: rem,
                        right: c3,
                    },
                )
            }
        }
    }

    // -----------------------------------------------------------------------
    // Value & Constant evaluation
    // -----------------------------------------------------------------------

    fn eval_func_const(
        &mut self,
        spec_id: u32,
        load_ty: TypeId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let is_bool_load = matches!(self.air.get_type(load_ty)?, AirType::Int(1));
        let is_i8_load = matches!(self.air.get_type(load_ty)?, AirType::Int(8));
        let is_float_load = matches!(
            self.air.get_type(load_ty)?,
            AirType::Float | AirType::Half | AirType::Double
        );

        // If a concrete specialization value was supplied, emit a literal directly!
        if let Some(&fcv) = self.options.function_constants.get(&spec_id) {
            let expr = match fcv {
                FunctionConstantValue::Bool(b) => {
                    if is_bool_load {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(b)))
                    } else {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(u32::from(b))))
                    }
                }
                FunctionConstantValue::U32(u) => {
                    if is_bool_load {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(u != 0)))
                    } else if is_float_load {
                        self.emit_f32_lit(f32::from_bits(u), out)
                    } else {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(u)))
                    }
                }
                FunctionConstantValue::I32(i) => {
                    if is_bool_load {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(i != 0)))
                    } else if is_float_load {
                        self.emit_f32_lit(i as f32, out)
                    } else {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(i as u32)))
                    }
                }
                FunctionConstantValue::F32(f) => {
                    if is_float_load {
                        self.emit_f32_lit(f, out)
                    } else {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                            f.to_bits(),
                        )))
                    }
                }
            };
            return Ok(expr);
        }

        // If WGSL override was declared for this function constant:
        if let Some(&ov) = self.fc_overrides.get(&spec_id) {
            let ov_expr = self.add_pre_emit(naga::Expression::Override(ov));
            let ov_ty = self.module.overrides[ov].ty;
            let ov_is_bool = ov_ty == self.ty_bool;
            if ov_is_bool && is_i8_load {
                let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: ov_expr,
                        accept: one,
                        reject: zero,
                    },
                ));
            }
            return Ok(ov_expr);
        }

        // Default zero value for unspecified function constant.
        let nty = self.lower_value_type(load_ty)?;
        Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)))
    }

    fn eval_bool(
        &mut self,
        val_id: ValueId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let v = self.eval_value(val_id, out)?;
        let ty = self.air.resolve_value(self.func, val_id)?.ty;
        if matches!(self.air.get_type(ty)?, AirType::Int(1)) {
            Ok(v)
        } else {
            let z = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
            Ok(self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::NotEqual,
                    left: v,
                    right: z,
                },
            ))
        }
    }

    fn eval_value(
        &mut self,
        val_id: ValueId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        self.eval_value_inner(val_id, out, 0)
    }

    fn eval_value_inner(
        &mut self,
        val_id: ValueId,
        out: &mut naga::Block,
        depth: u32,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(AirError::Lower(
                "constant evaluation recursion depth limit exceeded".to_string(),
            ));
        }
        // 1. Check lexical scopes (preserves uniformity for entry-loaded read-only values!).
        for scope in self.scope_stack.iter().rev() {
            if let Some(&h) = scope.get(&val_id) {
                return Ok(h);
            }
        }
        // 2. Check spill variable (for PHIs or cross-block values outside enclosing lexical scope).
        if let Some(&lv) = self.spill_vars.get(&val_id) {
            let ptr = self.add_pre_emit(naga::Expression::LocalVariable(lv));
            return Ok(self.emit_expr(out, naga::Expression::Load { pointer: ptr }));
        }
        // 3. Evaluate module or function constant.
        let air_val = self.air.resolve_value(self.func, val_id)?.clone();
        match air_val.kind {
            AirValueKind::Const(c) => self.eval_const_inner(&c, air_val.ty, out, depth + 1),
            _ => Err(AirError::Lower(format!(
                "SSA value {val_id} used before definition or out of scope"
            ))),
        }
    }

    fn eval_const_inner(
        &mut self,
        c: &AirConst,
        ty_id: TypeId,
        out: &mut naga::Block,
        depth: u32,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(AirError::Lower(
                "constant evaluation recursion depth limit exceeded".to_string(),
            ));
        }
        if self.naga_fn.expressions.len() > MAX_NAGA_EXPRS {
            return Err(AirError::Lower(
                "emitted Naga expression budget exceeded".to_string(),
            ));
        }
        match c {
            AirConst::Null | AirConst::Undef | AirConst::Poison => {
                let nty = self.lower_value_type(ty_id)?;
                Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)))
            }
            AirConst::Int(n) => match self.air.get_type(ty_id)? {
                AirType::Int(1) => Ok(self.add_pre_emit(naga::Expression::Literal(
                    naga::Literal::Bool((*n & 1) != 0),
                ))),
                AirType::Int(bits) if *bits > 1 && *bits < 32 => {
                    let mask = (1u64 << *bits) - 1;
                    Ok(self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        (*n & mask) as u32,
                    ))))
                }
                _ => Ok(self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                    *n as u32,
                )))),
            },
            AirConst::Float16(bits) => {
                let f = f16_bits_to_f32(*bits);
                Ok(self.emit_f32_lit(f, out))
            }
            AirConst::Float32(f) => Ok(self.emit_f32_lit(*f, out)),
            AirConst::Float64(f) => Ok(self.emit_f32_lit(*f as f32, out)),
            AirConst::Data(items) => {
                let (elem_ty, count) = match self.air.get_type(ty_id)? {
                    AirType::Vector { elem, len } => (*elem, *len as usize),
                    AirType::Array { elem, len } => {
                        let count = usize::try_from(*len).map_err(|_| {
                            AirError::Lower("constant array length overflow".to_string())
                        })?;
                        (*elem, count)
                    }
                    _ => {
                        let nty = self.lower_value_type(ty_id)?;
                        return Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)));
                    }
                };
                if count > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "constant aggregate element count {count} exceeds {MAX_UNROLLED_AGG_ELEMS}"
                    )));
                }
                let nty = self.lower_value_type(ty_id)?;
                if count == 0 {
                    return Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)));
                }
                let elem_air = self.air.get_type(elem_ty)?.clone();
                let mut comps = Vec::with_capacity(count);
                for i in 0..count {
                    let raw = items.get(i).copied().unwrap_or(0);
                    let e = match elem_air {
                        AirType::Float => self.emit_f32_lit(f32::from_bits(raw as u32), out),
                        AirType::Half => self.emit_f32_lit(f16_bits_to_f32(raw as u16), out),
                        AirType::Double => self.emit_f32_lit(f64::from_bits(raw) as f32, out),
                        AirType::Int(1) => self.add_pre_emit(naga::Expression::Literal(
                            naga::Literal::Bool((raw & 1) != 0),
                        )),
                        AirType::Int(bits) if bits > 1 && bits < 32 => {
                            let mask = (1u64 << bits) - 1;
                            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                                (raw & mask) as u32,
                            )))
                        }
                        _ => self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                            raw as u32,
                        ))),
                    };
                    comps.push(e);
                }
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                ))
            }
            AirConst::Aggregate(items) => {
                if items.len() > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "constant aggregate item count {} exceeds {MAX_UNROLLED_AGG_ELEMS}",
                        items.len()
                    )));
                }
                let nty = self.lower_value_type(ty_id)?;
                if items.is_empty() {
                    return Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)));
                }
                let mut comps = Vec::with_capacity(items.len());
                for &item_id in items {
                    comps.push(self.eval_value_inner(item_id, out, depth + 1)?);
                }
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                ))
            }
            AirConst::ConstBinOp { op, lhs, rhs } => {
                let l = self.eval_value_inner(*lhs, out, depth + 1)?;
                let r = self.eval_value_inner(*rhs, out, depth + 1)?;
                self.emit_binop(*op, ty_id, l, r, out)
            }
            AirConst::ConstCast { op, val } => {
                let src_ty = self.air.resolve_value(self.func, *val)?.ty;
                let src = self.eval_value_inner(*val, out, depth + 1)?;
                match op {
                    CastOp::BitCast => self.emit_value_bitcast(src, src_ty, ty_id, out),
                    CastOp::Trunc => {
                        if matches!(self.air.get_type(ty_id)?, AirType::Int(1)) {
                            let one = self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::U32(1),
                            ));
                            let zero = self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::U32(0),
                            ));
                            let masked = self.emit_expr(
                                out,
                                naga::Expression::Binary {
                                    op: naga::BinaryOperator::And,
                                    left: src,
                                    right: one,
                                },
                            );
                            Ok(self.emit_expr(
                                out,
                                naga::Expression::Binary {
                                    op: naga::BinaryOperator::NotEqual,
                                    left: masked,
                                    right: zero,
                                },
                            ))
                        } else {
                            self.mask_narrow_uint(src, ty_id, out)
                        }
                    }
                    CastOp::ZExt => {
                        if matches!(self.air.get_type(src_ty)?, AirType::Int(1)) {
                            let one = self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::U32(1),
                            ));
                            let zero = self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::U32(0),
                            ));
                            Ok(self.emit_expr(
                                out,
                                naga::Expression::Select {
                                    condition: src,
                                    accept: one,
                                    reject: zero,
                                },
                            ))
                        } else {
                            self.mask_narrow_uint(src, src_ty, out)
                        }
                    }
                    CastOp::SExt => {
                        if matches!(self.air.get_type(src_ty)?, AirType::Int(1)) {
                            let neg1 = self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::U32(u32::MAX),
                            ));
                            let zero = self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::U32(0),
                            ));
                            let v = self.emit_expr(
                                out,
                                naga::Expression::Select {
                                    condition: src,
                                    accept: neg1,
                                    reject: zero,
                                },
                            );
                            self.mask_narrow_uint(v, ty_id, out)
                        } else {
                            let s = self.as_signed(src, src_ty, out)?;
                            let u = self.bitcast_kind(s, naga::ScalarKind::Uint, out);
                            self.mask_narrow_uint(u, ty_id, out)
                        }
                    }
                    CastOp::FpToUi => {
                        let u = self.emit_expr(
                            out,
                            naga::Expression::As {
                                expr: src,
                                kind: naga::ScalarKind::Uint,
                                convert: Some(4),
                            },
                        );
                        self.mask_narrow_uint(u, ty_id, out)
                    }
                    CastOp::FpToSi => {
                        let s = self.emit_expr(
                            out,
                            naga::Expression::As {
                                expr: src,
                                kind: naga::ScalarKind::Sint,
                                convert: Some(4),
                            },
                        );
                        let u = self.bitcast_kind(s, naga::ScalarKind::Uint, out);
                        self.mask_narrow_uint(u, ty_id, out)
                    }
                    CastOp::UiToFp => {
                        let u = if matches!(self.air.get_type(src_ty)?, AirType::Int(1)) {
                            let one = self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::U32(1),
                            ));
                            let zero = self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::U32(0),
                            ));
                            self.emit_expr(
                                out,
                                naga::Expression::Select {
                                    condition: src,
                                    accept: one,
                                    reject: zero,
                                },
                            )
                        } else {
                            self.mask_narrow_uint(src, src_ty, out)?
                        };
                        Ok(self.emit_expr(
                            out,
                            naga::Expression::As {
                                expr: u,
                                kind: naga::ScalarKind::Float,
                                convert: Some(4),
                            },
                        ))
                    }
                    CastOp::SiToFp => {
                        if matches!(self.air.get_type(src_ty)?, AirType::Int(1)) {
                            let neg1 = self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::F32(-1.0),
                            ));
                            let zero = self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::F32(0.0),
                            ));
                            Ok(self.emit_expr(
                                out,
                                naga::Expression::Select {
                                    condition: src,
                                    accept: neg1,
                                    reject: zero,
                                },
                            ))
                        } else {
                            let s = self.as_signed(src, src_ty, out)?;
                            Ok(self.emit_expr(
                                out,
                                naga::Expression::As {
                                    expr: s,
                                    kind: naga::ScalarKind::Float,
                                    convert: Some(4),
                                },
                            ))
                        }
                    }
                    CastOp::FpExt | CastOp::FpTrunc | CastOp::PtrToInt | CastOp::IntToPtr
                    | CastOp::AddrSpaceCast => Ok(src),
                }
            }
            AirConst::ConstGep { .. } => Err(AirError::Lower(
                "pointer constant GEP used where value expected".to_string(),
            )),
        }
    }

    /// Emit an `f32` literal safely: WebGPU WGSL forbids both non-finite `f32` literals AND
    /// const-evaluated `bitcast<f32>(0xff800000u)` in Dawn/Tint, so non-finite values are
    /// materialized through a runtime function-scope local variable before `bitcast<f32>`.
    fn emit_f32_lit(&mut self, f: f32, out: &mut naga::Block) -> naga::Handle<naga::Expression> {
        if f.is_finite() {
            self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(f)))
        } else {
            let tmp_var = match self.nonfinite_tmp_var {
                Some(lv) => lv,
                None => {
                    let lv = self.naga_fn.local_variables.append(
                        naga::LocalVariable {
                            name: Some("_air_nf_bits".to_string()),
                            ty: self.ty_u32,
                            init: None,
                        },
                        naga::Span::UNDEFINED,
                    );
                    self.nonfinite_tmp_var = Some(lv);
                    lv
                }
            };
            let bits = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                f.to_bits(),
            )));
            let ptr = self.add_pre_emit(naga::Expression::LocalVariable(tmp_var));
            out.push(
                naga::Statement::Store {
                    pointer: ptr,
                    value: bits,
                },
                naga::Span::UNDEFINED,
            );
            let runtime_bits = self.emit_expr(out, naga::Expression::Load { pointer: ptr });
            self.bitcast_kind(runtime_bits, naga::ScalarKind::Float, out)
        }
    }

    // -----------------------------------------------------------------------
    // Type & signedness helpers
    // -----------------------------------------------------------------------

    fn switch_case_mask(&self, cond_ty: TypeId) -> u32 {
        match self.int_elem_bits(cond_ty) {
            Some(bits) if bits > 0 && bits < 32 => (1u32 << bits) - 1,
            _ => u32::MAX,
        }
    }

    fn normalize_switch_selector(
        &mut self,
        raw: naga::Handle<naga::Expression>,
        cond_ty: TypeId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if matches!(self.air.get_type(cond_ty)?, AirType::Int(1)) {
            let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
            let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
            Ok(self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: raw,
                    accept: one,
                    reject: zero,
                },
            ))
        } else {
            self.mask_narrow_uint(raw, cond_ty, out)
        }
    }

    fn signed_naga_type_like(
        &mut self,
        ty_id: TypeId,
    ) -> Result<naga::Handle<naga::Type>, AirError> {
        match self.air.get_type(ty_id)? {
            AirType::Vector { len, .. } => {
                let vs = to_vec_size(*len)?;
                Ok(add_type(
                    &mut self.module,
                    naga::TypeInner::Vector {
                        size: vs,
                        scalar: naga::Scalar::I32,
                    },
                    None,
                ))
            }
            _ => Ok(add_type(
                &mut self.module,
                naga::TypeInner::Scalar(naga::Scalar::I32),
                None,
            )),
        }
    }

    fn lower_value_type(&mut self, ty_id: TypeId) -> Result<naga::Handle<naga::Type>, AirError> {
        let mut visiting = BTreeSet::new();
        self.lower_value_type_inner(ty_id, 0, &mut visiting)
    }

    fn lower_value_type_inner(
        &mut self,
        ty_id: TypeId,
        depth: u32,
        visiting: &mut BTreeSet<TypeId>,
    ) -> Result<naga::Handle<naga::Type>, AirError> {
        if let Some(&h) = self.type_cache.get(&ty_id) {
            return Ok(h);
        }
        if depth > MAX_RECURSION_DEPTH {
            return Err(AirError::Lower(
                "type lowering recursion depth limit exceeded".to_string(),
            ));
        }
        if !visiting.insert(ty_id) {
            return Err(AirError::Lower(format!(
                "cyclic type definition at type id {ty_id}"
            )));
        }
        let res = (|| -> Result<naga::Handle<naga::Type>, AirError> {
            let h = match self.air.get_type(ty_id)?.clone() {
                AirType::Int(1) => self.ty_bool,
                AirType::Int(_) => self.ty_u32,
                AirType::Half | AirType::Float | AirType::Double | AirType::BFloat => self.ty_f32,
                AirType::Vector { elem, len } => {
                    if len > 64 {
                        return Err(AirError::Lower(format!(
                            "vector length {len} exceeds maximum 64"
                        )));
                    }
                    let scalar = self.lower_scalar(elem)?;
                    if let Ok(vs) = to_vec_size(len) {
                        add_type(
                            &mut self.module,
                            naga::TypeInner::Vector { size: vs, scalar },
                            None,
                        )
                    } else {
                        // Wide vector (> 4 lanes): lower as fixed-size array.
                        let base = self.lower_value_type_inner(elem, depth + 1, visiting)?;
                        let stride = u32::from(scalar.width).max(4);
                        add_type(
                            &mut self.module,
                            naga::TypeInner::Array {
                                base,
                                size: naga::ArraySize::Constant(
                                    NonZeroU32::new(len.max(1)).expect("non-zero"),
                                ),
                                stride,
                            },
                            None,
                        )
                    }
                }
                AirType::Array { elem, len } => {
                    let base = self.lower_value_type_inner(elem, depth + 1, visiting)?;
                    let len32 = u32::try_from(len)
                        .map_err(|_| AirError::Lower("array length exceeds u32".to_string()))?;
                    if len32 > 65_536 {
                        return Err(AirError::Lower(format!(
                            "array length {len32} exceeds maximum 65536"
                        )));
                    }
                    let (esz, ealign) = self.naga_type_size_align(base);
                    let stride = esz
                        .checked_next_multiple_of(ealign.max(1))
                        .ok_or_else(|| AirError::Lower("naga array stride overflow".to_string()))?
                        .max(4);
                    add_type(
                        &mut self.module,
                        naga::TypeInner::Array {
                            base,
                            size: naga::ArraySize::Constant(
                                NonZeroU32::new(len32.max(1)).expect("non-zero"),
                            ),
                            stride,
                        },
                        None,
                    )
                }
                AirType::Struct { fields, .. } => {
                    if fields.len() > 256 {
                        return Err(AirError::Lower(format!(
                            "struct field count {} exceeds maximum 256",
                            fields.len()
                        )));
                    }
                    let mut members = Vec::with_capacity(fields.len());
                    let mut offset = 0u32;
                    let mut max_align = 1u32;
                    for (i, &fty) in fields.iter().enumerate() {
                        let mty = self.lower_value_type_inner(fty, depth + 1, visiting)?;
                        let (msz, malign) = self.naga_type_size_align(mty);
                        let malign = malign.max(1);
                        max_align = max_align.max(malign);
                        offset = offset.checked_next_multiple_of(malign).ok_or_else(|| {
                            AirError::Lower("naga struct member offset overflow".to_string())
                        })?;
                        members.push(naga::StructMember {
                            name: Some(format!("f{i}")),
                            ty: mty,
                            binding: None,
                            offset,
                        });
                        offset = offset.checked_add(msz).ok_or_else(|| {
                            AirError::Lower("naga struct span overflow".to_string())
                        })?;
                    }
                    if members.is_empty() {
                        // Naga structs must have at least one member.
                        members.push(naga::StructMember {
                            name: Some("_pad".to_string()),
                            ty: self.ty_u32,
                            binding: None,
                            offset: 0,
                        });
                        offset = 4;
                        max_align = 4;
                    }
                    let span = offset
                        .checked_next_multiple_of(max_align)
                        .ok_or_else(|| AirError::Lower("naga struct span overflow".to_string()))?;
                    add_type(
                        &mut self.module,
                        naga::TypeInner::Struct { members, span },
                        None,
                    )
                }
                AirType::Pointer { .. } => self.ty_u32,
                other => {
                    return Err(AirError::Lower(format!(
                        "cannot lower AIR type {other:?} to Naga value type"
                    )));
                }
            };
            self.type_cache.insert(ty_id, h);
            Ok(h)
        })();
        visiting.remove(&ty_id);
        res
    }

    fn lower_scalar(&self, ty_id: TypeId) -> Result<naga::Scalar, AirError> {
        match self.air.get_type(ty_id)? {
            AirType::Int(1) => Ok(naga::Scalar::BOOL),
            AirType::Int(_) => Ok(naga::Scalar::U32),
            AirType::Half | AirType::Float | AirType::Double | AirType::BFloat => {
                Ok(naga::Scalar::F32)
            }
            other => Err(AirError::Lower(format!(
                "expected scalar type, got {other:?}"
            ))),
        }
    }

    fn naga_type_size_align(&mut self, ty: naga::Handle<naga::Type>) -> (u32, u32) {
        if let Some(&cached) = self.naga_size_cache.get(&ty) {
            return cached;
        }
        let res = match self.module.types[ty].inner.clone() {
            naga::TypeInner::Scalar(s) => {
                let w = u32::from(s.width).max(1);
                (w, w)
            }
            naga::TypeInner::Vector { size, scalar } => {
                let w = u32::from(scalar.width).max(1);
                let n = u32::from(size);
                let align = (if n == 3 { 4 } else { n }) * w;
                (n * w, align)
            }
            naga::TypeInner::Array {
                base,
                size: naga::ArraySize::Constant(n),
                stride,
            } => {
                let (_, ba) = self.naga_type_size_align(base);
                (n.get().saturating_mul(stride), ba)
            }
            naga::TypeInner::Struct { span, members } => {
                let mut ma = 1u32;
                for m in &members {
                    ma = ma.max(self.naga_type_size_align(m.ty).1);
                }
                (span, ma)
            }
            _ => (4, 4),
        };
        self.naga_size_cache.insert(ty, res);
        res
    }

    fn int_elem_bits(&self, ty_id: TypeId) -> Option<u32> {
        match self.air.get_type(ty_id).ok()? {
            AirType::Int(b) => Some(*b),
            AirType::Vector { elem, .. } => match self.air.get_type(*elem).ok()? {
                AirType::Int(b) => Some(*b),
                _ => None,
            },
            _ => None,
        }
    }

    fn splat_u32_like(
        &mut self,
        ty_id: TypeId,
        val: u32,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(val)));
        if let AirType::Vector { len, .. } = self.air.get_type(ty_id)? {
            let vs = to_vec_size(*len)?;
            Ok(self.emit_expr(
                out,
                naga::Expression::Splat {
                    size: vs,
                    value: lit,
                },
            ))
        } else {
            Ok(lit)
        }
    }

    fn mask_narrow_uint(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        ty_id: TypeId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let Some(bits) = self.int_elem_bits(ty_id) else {
            return Ok(expr);
        };
        if bits == 0 || bits == 1 || bits >= 32 {
            return Ok(expr);
        }
        let mask_val = (1u32 << bits) - 1;
        let mask = self.splat_u32_like(ty_id, mask_val, out)?;
        Ok(self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: expr,
                right: mask,
            },
        ))
    }

    fn mask_u32_bits(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        bits: u32,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let mask = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
            (1u32 << bits) - 1,
        )));
        self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: expr,
                right: mask,
            },
        )
    }

    /// Reinterpret canonical `u32` / `vecN<u32>` as signed `i32` / `vecN<i32>`,
    /// sign-extending narrow integer widths (`i8`/`i16`).
    fn as_signed(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        ty_id: TypeId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let bits = self.int_elem_bits(ty_id).unwrap_or(32);
        if bits > 1 && bits < 32 {
            let sh = self.splat_u32_like(ty_id, 32 - bits, out)?;
            let shl = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::ShiftLeft,
                    left: expr,
                    right: sh,
                },
            );
            let s = self.bitcast_kind(shl, naga::ScalarKind::Sint, out);
            Ok(self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::ShiftRight,
                    left: s,
                    right: sh,
                },
            ))
        } else {
            Ok(self.bitcast_kind(expr, naga::ScalarKind::Sint, out))
        }
    }

    fn bitcast_kind(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        kind: naga::ScalarKind,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        self.emit_expr(
            out,
            naga::Expression::As {
                expr,
                kind,
                convert: None,
            },
        )
    }

    fn offset_to_u32_expr(
        &mut self,
        offset: ByteOffset,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        match offset {
            ByteOffset::Const(c) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(c)))
            }
            ByteOffset::WordDynamic(w) => {
                let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: w,
                        right: c2,
                    },
                )
            }
            ByteOffset::Dynamic(h) => h,
        }
    }

    fn const_u32(&self, val_id: ValueId) -> Option<u32> {
        let v = self.air.resolve_value(self.func, val_id).ok()?;
        match v.kind {
            AirValueKind::Const(AirConst::Int(n)) => Some(n as u32),
            AirValueKind::Const(AirConst::Null) => Some(0),
            _ => None,
        }
    }

    fn const_i64(&self, val_id: ValueId) -> Option<i64> {
        let v = self.air.resolve_value(self.func, val_id).ok()?;
        match v.kind {
            AirValueKind::Const(AirConst::Int(n)) => {
                let bits = match self.air.get_type(v.ty).ok()? {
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

    fn extract_const_int_vec(
        &self,
        val_id: ValueId,
        expected_len: usize,
    ) -> Result<Vec<Option<u32>>, AirError> {
        let v = self.air.resolve_value(self.func, val_id)?;
        match &v.kind {
            AirValueKind::Const(AirConst::Null) => Ok(vec![Some(0); expected_len]),
            AirValueKind::Const(AirConst::Undef | AirConst::Poison) => Ok(vec![None; expected_len]),
            AirValueKind::Const(AirConst::Data(items)) => {
                Ok(items.iter().map(|&x| Some(x as u32)).collect())
            }
            AirValueKind::Const(AirConst::Aggregate(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for &it in items {
                    let iv = self.air.resolve_value(self.func, it)?;
                    match iv.kind {
                        AirValueKind::Const(AirConst::Int(n)) => out.push(Some(n as u32)),
                        AirValueKind::Const(AirConst::Null) => out.push(Some(0)),
                        _ => out.push(None),
                    }
                }
                Ok(out)
            }
            _ => Err(AirError::Lower(
                "shufflevector mask must be a constant vector".to_string(),
            )),
        }
    }

    fn callee_name(&self, val_id: ValueId) -> Option<&str> {
        let v = self.air.resolve_value(self.func, val_id).ok()?;
        match v.kind {
            AirValueKind::Function(idx) => Some(self.air.functions[idx].name.as_str()),
            _ => None,
        }
    }

    // -----------------------------------------------------------------------
    // Expression arena & lexical scope management
    // -----------------------------------------------------------------------

    fn add_pre_emit(&mut self, expr: naga::Expression) -> naga::Handle<naga::Expression> {
        self.naga_fn
            .expressions
            .append(expr, naga::Span::UNDEFINED)
    }

    fn try_eval_const_u32_expr(&self, h: naga::Handle<naga::Expression>) -> Option<u32> {
        match self.naga_fn.expressions[h] {
            naga::Expression::Literal(naga::Literal::U32(v)) => Some(v),
            naga::Expression::Literal(naga::Literal::I32(v)) => Some(v as u32),
            naga::Expression::ZeroValue(ty)
                if matches!(
                    self.module.types[ty].inner,
                    naga::TypeInner::Scalar(naga::Scalar::U32 | naga::Scalar::I32)
                ) =>
            {
                Some(0)
            }
            _ => None,
        }
    }

    fn try_eval_const_bool_expr(&self, h: naga::Handle<naga::Expression>) -> Option<bool> {
        match self.naga_fn.expressions[h] {
            naga::Expression::Literal(naga::Literal::Bool(b)) => Some(b),
            naga::Expression::ZeroValue(ty) if ty == self.ty_bool => Some(false),
            _ => None,
        }
    }

    fn emit_expr(
        &mut self,
        out: &mut naga::Block,
        expr: naga::Expression,
    ) -> naga::Handle<naga::Expression> {
        // Lightweight constant folding on scalar literals (eliminates specialized function
        // constant comparisons, redundant `4u & 31u` shift masks, and constant selects).
        match expr {
            naga::Expression::Binary { op, left, right } => {
                if let (Some(a), Some(b)) = (
                    self.try_eval_const_u32_expr(left),
                    self.try_eval_const_u32_expr(right),
                ) {
                    let is_u32_pair = matches!(
                        (&self.naga_fn.expressions[left], &self.naga_fn.expressions[right]),
                        (
                            naga::Expression::Literal(naga::Literal::U32(_))
                                | naga::Expression::ZeroValue(_),
                            naga::Expression::Literal(naga::Literal::U32(_))
                                | naga::Expression::ZeroValue(_)
                        )
                    );
                    if is_u32_pair {
                        match op {
                            naga::BinaryOperator::And => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::U32(a & b),
                                ));
                            }
                            naga::BinaryOperator::InclusiveOr => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::U32(a | b),
                                ));
                            }
                            naga::BinaryOperator::ExclusiveOr => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::U32(a ^ b),
                                ));
                            }
                            naga::BinaryOperator::Add => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::U32(a.wrapping_add(b)),
                                ));
                            }
                            naga::BinaryOperator::Subtract => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::U32(a.wrapping_sub(b)),
                                ));
                            }
                            naga::BinaryOperator::Multiply => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::U32(a.wrapping_mul(b)),
                                ));
                            }
                            naga::BinaryOperator::ShiftLeft => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::U32(a.wrapping_shl(b & 31)),
                                ));
                            }
                            naga::BinaryOperator::ShiftRight => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::U32(a.wrapping_shr(b & 31)),
                                ));
                            }
                            naga::BinaryOperator::Equal => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::Bool(a == b),
                                ));
                            }
                            naga::BinaryOperator::NotEqual => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::Bool(a != b),
                                ));
                            }
                            _ => {}
                        }
                    }
                } else if let (Some(a), Some(b)) = (
                    self.try_eval_const_bool_expr(left),
                    self.try_eval_const_bool_expr(right),
                ) {
                    match op {
                        naga::BinaryOperator::LogicalAnd | naga::BinaryOperator::And => {
                            return self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::Bool(a && b),
                            ));
                        }
                        naga::BinaryOperator::LogicalOr | naga::BinaryOperator::InclusiveOr => {
                            return self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::Bool(a || b),
                            ));
                        }
                        naga::BinaryOperator::Equal => {
                            return self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::Bool(a == b),
                            ));
                        }
                        naga::BinaryOperator::NotEqual => {
                            return self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::Bool(a != b),
                            ));
                        }
                        _ => {}
                    }
                }
            }
            naga::Expression::Unary {
                op: naga::UnaryOperator::LogicalNot,
                expr: inner,
            } => {
                if let Some(b) = self.try_eval_const_bool_expr(inner) {
                    return self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(!b)));
                }
            }
            naga::Expression::Select {
                condition,
                accept,
                reject,
            } => {
                if let Some(b) = self.try_eval_const_bool_expr(condition) {
                    return if b { accept } else { reject };
                }
            }
            _ => {}
        }

        let start = self.naga_fn.expressions.len();
        let h = self
            .naga_fn
            .expressions
            .append(expr, naga::Span::UNDEFINED);
        let range = self.naga_fn.expressions.range_from(start);
        out.push(naga::Statement::Emit(range), naga::Span::UNDEFINED);
        h
    }

    fn bind_val(
        &mut self,
        vid: ValueId,
        expr: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) {
        if let Some(top) = self.scope_stack.last_mut() {
            top.insert(vid, expr);
        }
        // Always spill cross-block values to their LocalVariable so sibling blocks / StateMachine
        // can reload them cleanly, while lexically enclosed blocks STILL hit `scope_stack` first!
        if let Some(&lv) = self.spill_vars.get(&vid) {
            let ptr = self.add_pre_emit(naga::Expression::LocalVariable(lv));
            out.push(
                naga::Statement::Store {
                    pointer: ptr,
                    value: expr,
                },
                naga::Span::UNDEFINED,
            );
        }
    }

    fn bind_ptr(&mut self, vid: ValueId, pinfo: PtrInfo, out: &mut naga::Block) {
        if let Some(top) = self.ptr_scope_stack.last_mut() {
            top.insert(vid, pinfo);
        }
        if let Some(&ppv) = self.ptr_phi_vars.get(&vid) {
            let off = self.offset_to_u32_expr(pinfo.offset, out);
            let ptr = self.add_pre_emit(naga::Expression::LocalVariable(ppv.offset_var));
            out.push(
                naga::Statement::Store {
                    pointer: ptr,
                    value: off,
                },
                naga::Span::UNDEFINED,
            );
        }
    }

    fn push_scope(&mut self) {
        self.scope_stack.push(HashMap::new());
        self.ptr_scope_stack.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.scope_stack.pop();
        self.ptr_scope_stack.pop();
    }
}

fn add_type(
    module: &mut naga::Module,
    inner: naga::TypeInner,
    name: Option<String>,
) -> naga::Handle<naga::Type> {
    module
        .types
        .insert(naga::Type { name, inner }, naga::Span::UNDEFINED)
}

fn to_vec_size(len: u32) -> Result<naga::VectorSize, AirError> {
    match len {
        2 => Ok(naga::VectorSize::Bi),
        3 => Ok(naga::VectorSize::Tri),
        4 => Ok(naga::VectorSize::Quad),
        _ => Err(AirError::Lower(format!("unsupported vector length {len}"))),
    }
}

fn sanitize_ident(name: &str) -> String {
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

/// Convert IEEE-754 binary16 bit pattern to `f32`.
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal half -> normal f32.
            let mut m = frac;
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

fn for_each_inst_operand(inst: &AirInst, f: &mut impl FnMut(ValueId)) {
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
        AirInst::Load { ptr, .. } => f(*ptr),
        AirInst::Store { ptr, val, .. } | AirInst::AtomicRmw { ptr, val, .. } => {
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

#[cfg(test)]
mod tests {
    use super::*;
    use air2_core::air_ir::AirMd;

    fn empty_air_module() -> AirModule {
        AirModule {
            types: Vec::new(),
            globals: Vec::new(),
            functions: Vec::new(),
            module_values: Vec::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            sections: Vec::new(),
            target_triple: String::new(),
            data_layout: String::new(),
        }
    }

    #[test]
    fn cyclic_struct_type_is_rejected_without_stack_overflow() {
        let mut m = empty_air_module();
        m.types.push(AirType::Struct {
            name: Some("cycle".to_string()),
            packed: false,
            fields: vec![0],
        });
        assert!(m.type_layout(0, 0).is_err());
    }

    #[test]
    fn nonfinite_float_uses_runtime_local_bitcast_and_validates() {
        let mut m = empty_air_module();
        let ty_void = 0;
        let ty_i32 = 1;
        let ty_f32 = 2;
        let ty_ptr_f32 = 3;
        let ty_fn = 4;
        m.types = vec![
            AirType::Void,
            AirType::Int(32),
            AirType::Float,
            AirType::Pointer {
                pointee: Some(ty_f32),
                addr_space: 1,
            },
            AirType::Function {
                ret: ty_void,
                params: vec![ty_ptr_f32],
                vararg: false,
            },
        ];
        // Module values: 0 = kernel function, 1 = -inf f32 constant, 2 = i32 0 (slot index)
        m.module_values = vec![
            AirValue {
                ty: ty_fn,
                kind: AirValueKind::Function(0),
            },
            AirValue {
                ty: ty_f32,
                kind: AirValueKind::Const(AirConst::Float32(f32::NEG_INFINITY)),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(0)),
            },
        ];
        let arg_id = m.module_values.len();
        m.functions.push(AirFunction {
            name: "neg_inf_store".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_f32],
            is_proto: false,
            section: String::new(),
            arg_value_base: arg_id,
            local_values: vec![AirValue {
                ty: ty_ptr_f32,
                kind: AirValueKind::Arg(0),
            }],
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::Store {
                        ptr: arg_id,
                        val: 1,
                        align: 4,
                    },
                    AirInst::Ret { val: None },
                ],
            }],
            strtab_range: None,
        });
        // Minimal `air.kernel` metadata declaring arg 0 as `air.buffer` slot 0.
        m.metadata = vec![
            AirMd::Value { ty: ty_fn, val: 0 },
            AirMd::String("air.buffer".to_string()),
            AirMd::String("air.location_index".to_string()),
            AirMd::Value { ty: ty_i32, val: 2 },
            AirMd::Node(vec![Some(3), Some(1), Some(2), Some(3)]),
            AirMd::Node(vec![Some(4)]),
            AirMd::Node(vec![Some(0), None, Some(5)]),
        ];
        m.named_metadata
            .insert("air.kernel".to_string(), vec![6]);

        let lowered = lower_kernel(
            &m,
            "neg_inf_store",
            &CompileOptions {
                workgroup_size: [1, 1, 1],
                ..Default::default()
            },
        )
        .expect("neg_inf_store should validate cleanly in Naga");
        let wgsl = crate::to_wgsl(&lowered).expect("WGSL emission");
        assert!(
            wgsl.contains("_air_nf_bits"),
            "non-finite float must use runtime local var to satisfy Dawn/Tint:\n{wgsl}"
        );
    }

    #[test]
    fn signed_math_intrinsic_missing_args_returns_err_instead_of_panicking() {
        let mut m = empty_air_module();
        let ty_void = 0;
        let ty_i32 = 1;
        let ty_ptr_i32 = 2;
        let ty_fn = 3;
        let ty_smin_fn = 4;
        m.types = vec![
            AirType::Void,
            AirType::Int(32),
            AirType::Pointer {
                pointee: Some(ty_i32),
                addr_space: 1,
            },
            AirType::Function {
                ret: ty_void,
                params: vec![ty_ptr_i32],
                vararg: false,
            },
            AirType::Function {
                ret: ty_i32,
                params: vec![ty_i32, ty_i32],
                vararg: false,
            },
        ];
        m.module_values = vec![
            AirValue {
                ty: ty_fn,
                kind: AirValueKind::Function(0),
            },
            AirValue {
                ty: ty_smin_fn,
                kind: AirValueKind::Function(1),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(0)),
            },
        ];
        let arg_id = m.module_values.len();
        m.functions.push(AirFunction {
            name: "bad_smin".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_i32],
            is_proto: false,
            section: String::new(),
            arg_value_base: arg_id,
            local_values: vec![
                AirValue {
                    ty: ty_ptr_i32,
                    kind: AirValueKind::Arg(0),
                },
                AirValue {
                    ty: ty_i32,
                    kind: AirValueKind::Inst,
                },
            ],
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::Call {
                        result: Some(arg_id + 1),
                        ty: ty_i32,
                        callee: 1,
                        args: vec![],
                    },
                    AirInst::Ret { val: None },
                ],
            }],
            strtab_range: None,
        });
        m.functions.push(AirFunction {
            name: "llvm.smin.i32".to_string(),
            value_id: 1,
            func_ty: ty_smin_fn,
            ret_ty: ty_i32,
            param_tys: vec![ty_i32, ty_i32],
            is_proto: true,
            section: String::new(),
            arg_value_base: arg_id,
            local_values: vec![],
            blocks: vec![],
            strtab_range: None,
        });
        m.metadata = vec![
            AirMd::Value { ty: ty_fn, val: 0 },
            AirMd::String("air.buffer".to_string()),
            AirMd::String("air.location_index".to_string()),
            AirMd::Value { ty: ty_i32, val: 2 },
            AirMd::Node(vec![Some(3), Some(1), Some(2), Some(3)]),
            AirMd::Node(vec![Some(4)]),
            AirMd::Node(vec![Some(0), None, Some(5)]),
        ];
        m.named_metadata
            .insert("air.kernel".to_string(), vec![6]);

        assert!(lower_kernel(&m, "bad_smin", &CompileOptions::default()).is_err());
    }
}
