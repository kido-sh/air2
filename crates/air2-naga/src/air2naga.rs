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
    AirValueKind, AtomicRmwOp, BinOp, BlockId, CastOp, CmpPred, FuncConstMeta,
    FunctionConstantValue, KernelArgMeta, TypeId, UnOp, ValueId,
};
use air2_core::caps::SubgroupMatrixTier;
use air2_core::cfg::{CfgInfo, StructuredNode};
use air2_core::error::AirError;
use air2_core::graphics_ir::{
    parse_air_entry, ShaderArgKind, ShaderEntryMeta, ShaderStageKind, TextureDim,
    TextureSampleKind,
};

use crate::graphics::{to_naga_stage, GraphicsReflection, PendingColorInput, StageReturnPlan};

const MAX_WORKGROUP_BYTES: u32 = 32 * 1024;
/// Maximum byte size supported for Naga `AddressSpace::Immediate` (`64 * 4` bytes).
pub const MAX_IMMEDIATE_BYTES: u32 = 256;
const MAX_ALLOCA_BYTES: u32 = 16 * 1024;
const MAX_TOTAL_ALLOCA_BYTES: u32 = 64 * 1024;
const MAX_TOTAL_CONST_GLOBAL_WORDS: usize = 65_536;
const MAX_NAGA_EXPRS: usize = 131_072;
const MAX_UNROLLED_AGG_ELEMS: usize = 4096;
const MAX_INLINE_CALLS: usize = 64;
const MAX_INLINED_INSTS: usize = 32_768;
const MAX_MEMOP_UNROLL_BYTES: u32 = 4096;
const MAX_RECURSION_DEPTH: u32 = 24;
const MAX_ARRAY_LEN: u32 = 65_536;

const DEF_WG_SIZE: [u32; 3] = [64, 1, 1];
const DEF_DYN_TG_BYTES: u32 = 16 * 1024;
const WEBGPU_MIN_WG_MEM: u32 = 16 * 1024;

const U8_MASK: u32 = 0xFF;
const U16_MASK: u32 = 0xFFFF;
const BYTE_SPLAT_MUL: u32 = 0x0101_0101;
const SG32_LANE_MASK: u32 = 31;
const SG32_BASE_MASK: u32 = 0xFFFF_FFE0;

const F32_ABS_MASK: u32 = 0x7FFF_FFFF;
const F32_SIGN_MASK: u32 = 0x8000_0000;
const F32_EXP_MASK: u32 = 0x7F80_0000;
const F32_EXP_BIAS: i32 = 127;
const F32_EXP_SHIFT: u32 = 23;
const F32_EXP_ALL1: u32 = 0xFF;
const BF16_ROUND_BIAS: u32 = 0x7FFF;
const BF16_QNAN_BITS: u32 = 0x7FC0;
const F16_EXP_MASK: u16 = 0x1F;
const F16_FRAC_MASK: u16 = 0x03FF;
const F16_IMP_BIT: u32 = 0x0400;
const F16_EXP_MAX: u32 = 31;
const F16_SUBNORM_BIAS: i32 = 14;
const F16_TO_F32_EXP: u32 = 112;
const F16_TO_F32_FRAC: u32 = 13;

const MMA_VEC2_BYTES: u32 = 8;
const MMA_PP_VEC2S: u32 = 144;
const MMA_DUAL_VEC2S: u32 = 72;
const MMA_SINGLE_VEC2S: u32 = 40;
const SGM_STAGE_FLOATS: u32 = 192;

type PendingInlineCall = (usize, usize, usize, Option<ValueId>, Vec<ValueId>);
type PhiBlockEntry = (ValueId, TypeId, Vec<(ValueId, BlockId)>);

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
    /// Bind group index for Compute and Vertex bindings (`@group(bind_group)`).
    pub bind_group: u32,
    /// Bind group index for Fragment bindings (`@group(fragment_bind_group)`, default `1`).
    pub fragment_bind_group: u32,
    /// Optional explicit inter-stage varying location overrides keyed by Metal varying tag or name.
    pub varying_locations: BTreeMap<String, u32>,
    /// Optional per-Metal-texture-slot storage format overrides for `write` / `read_write` textures.
    pub storage_texture_formats: BTreeMap<u32, naga::StorageFormat>,
    /// Allow SPIR-V-only builtins (`BaseVertex`, `BaseInstance`, `PointSize`, `PointCoord`).
    /// Disabled by default for WebGPU WGSL compatibility; enabled for SPIR-V targets.
    pub allow_non_wgsl_builtins: bool,
    /// Allow SPIR-V `SPV_EXT_shader_stencil_export` (`[[stencil]]` fragment output).
    /// Disabled by default until enabled by a host GPU advertising `VK_EXT_shader_stencil_export`.
    pub allow_stencil_export: bool,
    /// Adaptive lowering tier for Apple `simdgroup_matrix_8x8` intrinsics.
    /// `Auto` defaults to Tier 1 (`Subgroups`) when compiling without explicit `TargetCaps`.
    pub matrix_tier: SubgroupMatrixTier,
    /// Optional exact Metal `dispatchThreads` grid dimensions `[gx, gy, gz]` for
    /// non-uniform threadgroup dispatches where `threads[d] % workgroup_size[d] != 0`.
    /// When set, `[[threads_per_grid]]` evaluates to this exact constant vector and
    /// out-of-bounds threads return early at kernel entry (when safe for uniformity).
    pub grid_size: Option<[u32; 3]>,
    /// Optional SPIR-V `OpExecutionModeId LocalSizeId` specialization constant base ID
    /// (`base`, `base + 1`, `base + 2`). `0` keeps static `OpExecutionMode LocalSize`
    /// (default for WGSL and backward-compatible SPIR-V callers); non-zero values
    /// (e.g. `1000` for custom SpecId bases, `65536` for Vulkan 1.3) emit runtime-specializable
    /// `LocalSizeId` SPIR-V for compute kernels. Ignored by WGSL output.
    pub local_size_spec_id_base: u32,
    /// Opt-in maximum byte size for promoting a small read-only Metal `constant`
    /// (`addr_space == 2`) buffer parameter into Naga `AddressSpace::Immediate`
    /// (WGSL `requires immediate_address_space;` / SPIR-V `PushConstant`).
    /// `0` (default) disables immediate lowering completely so existing Vulkan and
    /// WebGPU backends remain unchanged. Non-zero values are capped at
    /// `MAX_IMMEDIATE_BYTES` (`256`).
    pub max_immediate_bytes: u32,
    /// Optional explicit Naga IR optimizer pass selection. When `None`, resolves
    /// from the `AIR2_OPT_PASSES` environment variable (native) or the default pass set.
    pub opt_passes: Option<crate::opt::OptPasses>,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            workgroup_size: DEF_WG_SIZE,
            function_constants: BTreeMap::new(),
            emit_overrides_for_unspecified: false,
            dynamic_threadgroup_bytes: DEF_DYN_TG_BYTES,
            bind_group: 0,
            fragment_bind_group: 1,
            varying_locations: BTreeMap::new(),
            storage_texture_formats: BTreeMap::new(),
            allow_non_wgsl_builtins: false,
            allow_stencil_export: false,
            matrix_tier: SubgroupMatrixTier::Auto,
            grid_size: None,
            local_size_spec_id_base: 0,
            max_immediate_bytes: 0,
            opt_passes: None,
        }
    }
}

impl CompileOptions {
    /// Resolve effective concrete `SubgroupMatrixTier` (`Auto` defaults to `Subgroups`).
    pub fn effective_matrix_tier(&self) -> SubgroupMatrixTier {
        match self.matrix_tier {
            SubgroupMatrixTier::Auto => SubgroupMatrixTier::Subgroups,
            concrete => concrete,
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

/// Metadata describing a small read-only Metal `constant` buffer promoted into
/// Naga `AddressSpace::Immediate` (WGSL `var<immediate>` / SPIR-V `PushConstant`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImmediateBufferInfo {
    /// Original Metal `[[buffer(slot)]]` index.
    pub slot: u32,
    /// Size in bytes (4-byte aligned, `<= MAX_IMMEDIATE_BYTES`).
    pub size_bytes: u32,
}

/// Result of lowering a compute, vertex, or fragment shader from Apple AIR into validated Naga IR.
#[derive(Debug, Clone)]
pub struct LoweredKernel {
    pub entry_point: String,
    pub stage: ShaderStageKind,
    pub workgroup_size: [u32; 3],
    pub bindings: Vec<BufferBindingInfo>,
    pub immediate_buffer: Option<ImmediateBufferInfo>,
    pub graphics: GraphicsReflection,
    pub function_constants: Vec<u32>,
    pub uses_subgroups: bool,
    pub uses_subgroup_matrix: bool,
    pub uses_ray_query: bool,
    pub matrix_tier: SubgroupMatrixTier,
    pub module: naga::Module,
    pub module_info: naga::valid::ModuleInfo,
}

/// Lower a single Apple AIR compute, vertex, or fragment shader to a validated `naga::Module`.
pub fn lower_kernel(
    air: &AirModule,
    kernel_name: &str,
    options: &CompileOptions,
) -> Result<LoweredKernel, AirError> {
    lower_shader(air, kernel_name, None, options)
}

/// Lower a named Apple AIR entry point (compute, vertex, or fragment) with an optional stage hint.
pub fn lower_shader(
    air: &AirModule,
    shader_name: &str,
    stage_hint: Option<ShaderStageKind>,
    options: &CompileOptions,
) -> Result<LoweredKernel, AirError> {
    let entry_meta = parse_air_entry(air, shader_name, stage_hint)?;
    if entry_meta.stage == ShaderStageKind::Compute
        && (options.workgroup_size[0] == 0
            || options.workgroup_size[1] == 0
            || options.workgroup_size[2] == 0)
    {
        return Err(AirError::Lower(
            "workgroup_size components must be non-zero".to_string(),
        ));
    }

    let raw_func = &air.functions[entry_meta.fn_idx];
    if raw_func.is_proto || raw_func.blocks.is_empty() {
        return Err(AirError::Lower(format!(
            "{} shader '{shader_name}' has no body",
            entry_meta.stage.as_str()
        )));
    }

    // Inline any helper function calls inside the module (bounded) and simplify
    // correlated loop-cleanup diamonds before CFG structurization.
    let mut func = inline_helpers(air, raw_func)?;
    air2_core::cfg::simplify_correlated_branches(&mut func);
    let fc_map = air.parse_function_constants()?;

    let mut ctx = LowerCtx::new(air, &func, &entry_meta, &fc_map, options)?;
    ctx.build_module()?;

    // Validate the constructed Naga IR.
    let mut flags = naga::valid::ValidationFlags::all();
    if ctx
        .used_capabilities
        .contains(naga::valid::Capabilities::COOPERATIVE_MATRIX)
    {
        // Naga's uniformity analyzer conservatively marks all function-local
        // variables (used for SSA loop PHI counters) as non-uniform, causing
        // false-positive COOP_OPS rejections inside uniform GEMM K-loops.
        flags.remove(naga::valid::ValidationFlags::CONTROL_FLOW_UNIFORMITY);
    }
    let mut validator = naga::valid::Validator::new(flags, ctx.used_capabilities);
    if ctx
        .used_capabilities
        .contains(naga::valid::Capabilities::SUBGROUP)
    {
        let sg_stages = match entry_meta.stage {
            ShaderStageKind::Compute => naga::valid::ShaderStages::COMPUTE,
            ShaderStageKind::Fragment => naga::valid::ShaderStages::FRAGMENT,
            ShaderStageKind::Vertex => naga::valid::ShaderStages::VERTEX,
        };
        validator
            .subgroup_stages(sg_stages)
            .subgroup_operations(naga::valid::SubgroupOperationSet::all());
    }
    let module_info = validator
        .validate(&ctx.module)
        .map_err(|e| AirError::Validate(e.emit_to_string("")))?;

    let uses_subgroups = ctx
        .used_capabilities
        .intersects(naga::valid::Capabilities::SUBGROUP | naga::valid::Capabilities::SUBGROUP_BARRIER);
    let uses_subgroup_matrix = ctx
        .used_capabilities
        .contains(naga::valid::Capabilities::COOPERATIVE_MATRIX);
    let uses_ray_query = ctx
        .used_capabilities
        .contains(naga::valid::Capabilities::RAY_QUERY);
    let matrix_tier = options.effective_matrix_tier();
    let workgroup_size = if entry_meta.stage == ShaderStageKind::Compute {
        ctx.emitted_workgroup_size()
    } else {
        [0, 0, 0]
    };

    Ok(LoweredKernel {
        entry_point: ctx.entry_point_name,
        stage: entry_meta.stage,
        workgroup_size,
        bindings: ctx.binding_infos,
        immediate_buffer: ctx.immediate_buffer,
        graphics: ctx.graphics,
        function_constants: ctx.used_fc_ids.into_iter().collect(),
        uses_subgroups,
        uses_subgroup_matrix,
        uses_ray_query,
        matrix_tier,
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
pub(crate) enum PtrBase {
    Storage {
        global: naga::Handle<naga::GlobalVariable>,
        atomic: bool,
        read_only: bool,
    },
    Immediate {
        global: naga::Handle<naga::GlobalVariable>,
        num_words: u32,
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
    Texture {
        global: naga::Handle<naga::GlobalVariable>,
        dim: TextureDim,
        sample_kind: TextureSampleKind,
        is_storage: bool,
        storage_format: Option<naga::StorageFormat>,
    },
    Sampler {
        global: naga::Handle<naga::GlobalVariable>,
        comparison: bool,
    },
    AccelStruct {
        global: naga::Handle<naga::GlobalVariable>,
        is_instance: bool,
    },
    RayQuery {
        local: naga::Handle<naga::LocalVariable>,
        flip_front_face: bool,
    },
    FuncConst(u32),
    /// Buffer argument disabled by a `[[function_constant(P)]]` predicate evaluating to false.
    /// Speculatively hoisted loads return zero and stores are no-ops.
    DisabledFc,
    Null,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum ByteOffset {
    Const(u32),
    /// Byte offset equal to `word_idx * 4` (guaranteed 4-byte aligned, avoids `* 4 >> 2`).
    WordDynamic(naga::Handle<naga::Expression>),
    Dynamic(naga::Handle<naga::Expression>),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PtrInfo {
    pub(crate) base: PtrBase,
    pub(crate) offset: ByteOffset,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MmaScratchMode {
    /// Ping-pong double-buffered dual-tile (`144 vec2<f32>/sg` = 1,152 B/sg):
    /// 2 slots x (A[40] stride-5 + B[32] stride-4) -> only 1 `workgroupBarrier()` per MMA.
    PingPong,
    /// Single-buffered dual-tile (`72 vec2<f32>/sg` = 576 B/sg):
    /// A[40] stride-5 + B[32] stride-4 -> 2 `workgroupBarrier()` per MMA.
    DualTile,
    /// Compact single-tile fallback (`40 vec2<f32>/sg` = 320 B/sg):
    /// reused stride-5 tile -> 4 `workgroupBarrier()` per MMA.
    SingleTile,
}

#[derive(Debug, Clone, Copy)]
struct PtrPhiVar {
    base: PtrBase,
    offset_var: naga::Handle<naga::LocalVariable>,
    /// True when statically proven 4-byte aligned (`offset_var` stores u32 word offsets).
    word_aligned: bool,
}

pub(crate) struct LowerCtx<'a> {
    pub(crate) air: &'a AirModule,
    pub(crate) func: &'a AirFunction,
    pub(crate) entry_meta: &'a ShaderEntryMeta,
    pub(crate) fc_map: &'a BTreeMap<ValueId, FuncConstMeta>,
    pub(crate) options: &'a CompileOptions,

    pub(crate) module: naga::Module,
    pub(crate) naga_fn: naga::Function,
    pub(crate) entry_point_name: String,
    pub(crate) used_capabilities: naga::valid::Capabilities,
    pub(crate) binding_infos: Vec<BufferBindingInfo>,
    pub(crate) immediate_buffer: Option<ImmediateBufferInfo>,
    immediate_candidates: HashMap<ValueId, u32>,
    pub(crate) graphics: GraphicsReflection,
    pub(crate) stage_return_plan: Option<StageReturnPlan>,
    pub(crate) signed_stage_in_args: BTreeSet<ValueId>,
    pub(crate) bool_stage_in_args: BTreeSet<ValueId>,
    pub(crate) pending_color_inputs: Vec<PendingColorInput>,
    pub(crate) used_fc_ids: BTreeSet<u32>,

    // Cached common Naga types.
    pub(crate) ty_u32: naga::Handle<naga::Type>,
    pub(crate) ty_f32: naga::Handle<naga::Type>,
    pub(crate) ty_bool: naga::Handle<naga::Type>,
    pub(crate) ty_vec3_u32: naga::Handle<naga::Type>,
    pub(crate) ty_vec2_f32: naga::Handle<naga::Type>,
    pub(crate) ty_arr_u32_dyn: naga::Handle<naga::Type>,
    pub(crate) ty_arr_atomic_u32_dyn: naga::Handle<naga::Type>,

    // Type lowering cache (AirType TypeId -> Naga Type Handle for non-pointer value types).
    type_cache: HashMap<TypeId, naga::Handle<naga::Type>>,
    naga_size_cache: HashMap<naga::Handle<naga::Type>, (u32, u32)>,

    // Pointer provenance for globals, args, allocas, GEPs, bitcasts, and pointer-typed allocas.
    pub(crate) ptr_bases: HashMap<ValueId, PtrBase>,
    pub(crate) ptr_info: HashMap<ValueId, PtrInfo>,
    ptr_phi_vars: HashMap<ValueId, PtrPhiVar>,
    /// Pointer ValueIds statically proven to be 4-byte aligned at every execution.
    ptr_align4: BTreeSet<ValueId>,
    /// Tracked committed intersection results from `@air.intersect.*` calls.
    pub(crate) ray_intersect_results: HashMap<ValueId, crate::raytracing::RayIntersectResult>,
    /// Keyed by `(local_var, const_byte_offset)` (None = dynamic offset slot).
    alloca_stored_ptr_base: HashMap<(naga::Handle<naga::LocalVariable>, Option<u32>), PtrBase>,

    // Function constant Naga expressions (in `naga_fn.expressions` or `module.overrides`).
    fc_overrides: HashMap<u32, naga::Handle<naga::Override>>,

    // Entry point builtin argument handles.
    pub(crate) builtin_args: HashMap<AirBuiltin, naga::Handle<naga::Expression>>,
    pub(crate) arg_values: HashMap<ValueId, naga::Handle<naga::Expression>>,

    // Runtime helper local for materializing non-finite float bitcasts (WebGPU spec compliance).
    nonfinite_tmp_var: Option<naga::Handle<naga::LocalVariable>>,

    // SSA & spill management.
    spill_vars: HashMap<ValueId, naga::Handle<naga::LocalVariable>>,
    /// Known scalar constant values currently held in non-loop-header `spill_vars`
    /// (propagates specialized function constants through folded-If merge PHIs).
    const_spill_vals: HashMap<naga::Handle<naga::LocalVariable>, naga::Literal>,
    /// Block IDs that serve as `StructuredNode::Loop` headers (must never read `const_spill_vals`
    /// as loop-invariant constants for header PHIs).
    loop_header_blocks: BTreeSet<BlockId>,
    /// Currently emitting AIR basic block id.
    cur_block: BlockId,
    /// PHI nodes indexed by target block `to`.
    block_phis: BTreeMap<BlockId, Vec<PhiBlockEntry>>,
    /// Lexical expression scope stack (for zero-overhead uniform SSA preservation!).
    pub(crate) scope_stack: Vec<HashMap<ValueId, naga::Handle<naga::Expression>>>,
    /// Pointer offset expressions cached per lexical scope.
    ptr_scope_stack: Vec<HashMap<ValueId, PtrInfo>>,

    /// Set of values defined in a block and read in another block (or PHI).
    cross_block_vals: BTreeSet<ValueId>,
    /// Whether we are currently inside a StateMachine (forces spilling & rejects barriers).
    in_state_machine: bool,

    /// True if the kernel references any `air.simdgroup_matrix_8x8_*` intrinsic.
    has_simdgroup_matrix: bool,
    /// True if the kernel invokes any barrier intrinsic (or emulated Baseline subgroup ops).
    has_barriers: bool,
    /// True if the kernel uses hardware WGSL subgroup operations or builtins (T0/T1).
    will_use_subgroups: bool,
    /// True if the kernel lowers `air.simd_*` / `air.quad_*` via pure Baseline workgroup scratchpad.
    has_emulated_subgroups: bool,
    /// True when a 2D/3D workgroup is flattened to 1D `@workgroup_size(wx*wy*wz, 1, 1)`
    /// so `@builtin(subgroup_id)` / `@builtin(subgroup_invocation_id)` remain spec-valid
    /// while preserving exact logical `local_id`, `global_id`, and `workgroup_size`.
    flatten_workgroup_1d: bool,
    /// Lazily allocated compact workgroup scratchpad for MMA: `(global, mode)`.
    mma_scratch_var: Option<(naga::Handle<naga::GlobalVariable>, MmaScratchMode)>,
    /// Lazily allocated ping-pong slot toggle (`0u` / `1u`) for 1-barrier `MmaScratchMode::PingPong`.
    mma_slot_var: Option<naga::Handle<naga::LocalVariable>>,
    /// Lazily allocated reusable `vec2<f32>` accumulator local variable that enforces
    /// per-step FMA live-range termination in MMA loops (prevents 24-register spill!).
    mma_acc_var: Option<naga::Handle<naga::LocalVariable>>,
    /// Lazily allocated compact reused 8x8 workgroup staging array for Tier 0 (SubgroupMatrix).
    sgm_stage_var: Option<naga::Handle<naga::GlobalVariable>>,
    /// Lazily allocated compact workgroup scratchpad (`wg_total` u32 words) for Tier 2 (Baseline)
    /// subgroup and quadgroup emulation without `enable subgroups;`.
    sg_emul_var: Option<naga::Handle<naga::GlobalVariable>>,
    /// Active non-uniform predicate when emitting a barrier-aware predicated region.
    active_pred: Option<naga::Handle<naga::Expression>>,
    /// Map from AIR instruction result ValueId to its defining `(block_idx, inst_idx)`.
    pub(crate) val_def_inst: HashMap<ValueId, (BlockId, usize)>,

    total_alloca_bytes: u32,
    total_workgroup_bytes: u32,
    total_const_global_words: usize,
}

impl<'a> LowerCtx<'a> {
    fn new(
        air: &'a AirModule,
        func: &'a AirFunction,
        entry_meta: &'a ShaderEntryMeta,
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

        let tier = options.effective_matrix_tier();
        let baseline = tier == SubgroupMatrixTier::Baseline;
        let mut has_simdgroup_matrix = false;
        let mut has_subgroup_calls = false;
        let mut has_barriers = false;
        let mut val_def_inst = HashMap::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let Some(res) = inst.result_id() {
                    val_def_inst.insert(res, (bi, ii));
                }
                if let AirInst::Call { callee, .. } = inst {
                    if let Ok(AirValue {
                        kind: AirValueKind::Function(fidx),
                        ..
                    }) = air.resolve_value(func, *callee)
                    {
                        let cname = air.functions[*fidx].name.as_str();
                        if cname.starts_with("air.simdgroup_matrix_8x8_") {
                            has_simdgroup_matrix = true;
                        } else if cname.starts_with("air.simd_") || cname.starts_with("air.quad_") {
                            has_subgroup_calls = true;
                        } else if cname == "air.wg.barrier"
                            || cname.starts_with("air.wg.barrier.")
                            || cname.starts_with("air.simdgroup.barrier")
                        {
                            has_barriers = true;
                        }
                    }
                }
            }
        }
        let has_emulated_subgroups = baseline && has_subgroup_calls;
        if has_emulated_subgroups || has_simdgroup_matrix {
            // Emulated Baseline subgroup ops and scratchpad/staging MMA emit `workgroupBarrier()`,
            // so early non-uniform grid bounds returns must be suppressed just like explicit barriers.
            has_barriers = true;
        }
        let has_subgroup_builtins = !baseline
            && entry_meta.args.iter().any(|a| {
                matches!(
                    a,
                    ShaderArgKind::Builtin(
                        AirBuiltin::SubgroupLocalInvocationId
                            | AirBuiltin::SubgroupSize
                            | AirBuiltin::SubgroupId
                            | AirBuiltin::NumSubgroups
                    )
                )
            });
        let will_use_subgroups = !baseline
            && (has_subgroup_calls || has_subgroup_builtins || has_simdgroup_matrix);
        let flatten_workgroup_1d = entry_meta.stage == ShaderStageKind::Compute
            && options.local_size_spec_id_base == 0
            && (options.workgroup_size[1] > 1 || options.workgroup_size[2] > 1)
            && will_use_subgroups;

        let ep_name = sanitize_ident(&func.name);
        let naga_fn = naga::Function {
            name: Some(ep_name.clone()),
            ..Default::default()
        };

        Ok(Self {
            air,
            func,
            entry_meta,
            fc_map,
            options,
            module,
            naga_fn,
            entry_point_name: ep_name,
            used_capabilities: naga::valid::Capabilities::empty(),
            binding_infos: Vec::new(),
            immediate_buffer: None,
            immediate_candidates: HashMap::new(),
            graphics: GraphicsReflection::default(),
            stage_return_plan: None,
            signed_stage_in_args: BTreeSet::new(),
            bool_stage_in_args: BTreeSet::new(),
            pending_color_inputs: Vec::new(),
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
            ptr_align4: BTreeSet::new(),
            ray_intersect_results: HashMap::new(),
            alloca_stored_ptr_base: HashMap::new(),
            fc_overrides: HashMap::new(),
            builtin_args: HashMap::new(),
            arg_values: HashMap::new(),
            nonfinite_tmp_var: None,
            spill_vars: HashMap::new(),
            const_spill_vals: HashMap::new(),
            loop_header_blocks: BTreeSet::new(),
            cur_block: 0,
            block_phis: BTreeMap::new(),
            scope_stack: vec![HashMap::new()],
            ptr_scope_stack: vec![HashMap::new()],
            cross_block_vals: BTreeSet::new(),
            in_state_machine: false,
            has_simdgroup_matrix,
            has_barriers,
            will_use_subgroups,
            has_emulated_subgroups,
            flatten_workgroup_1d,
            mma_scratch_var: None,
            mma_slot_var: None,
            mma_acc_var: None,
            sgm_stage_var: None,
            sg_emul_var: None,
            active_pred: None,
            val_def_inst,
            total_alloca_bytes: 0,
            total_workgroup_bytes: 0,
            total_const_global_words: 0,
        })
    }

    fn emitted_workgroup_size(&self) -> [u32; 3] {
        if self.flatten_workgroup_1d {
            [
                self.options.workgroup_size[0]
                    .saturating_mul(self.options.workgroup_size[1])
                    .saturating_mul(self.options.workgroup_size[2]),
                1,
                1,
            ]
        } else {
            self.options.workgroup_size
        }
    }

    fn build_module(&mut self) -> Result<(), AirError> {
        // 0. Static 4-byte pointer alignment analysis (enables word-offset pointer PHIs,
        // aligned 32-bit `llvm.memcpy`/`memset`/`memmove` copies, and avoids unnecessary
        // `array<atomic<u32>>` workgroup/storage tiles).
        self.ptr_align4 = self.compute_ptr_align4();

        // 1. Pre-scan pointer origins to detect which buffers / workgroup vars / textures / samplers are used.
        let (accessed_roots, written_roots, atomic_roots) = self.prescan_memory_usage();
        self.immediate_candidates =
            self.analyze_immediate_candidates(&accessed_roots, &written_roots, &atomic_roots);
        let gscan = self.prescan_graphics_resources();

        // 2. Declare storage buffers, dynamic threadgroup buffers, textures, samplers, stage inputs, and builtins.
        self.setup_shader_args(&accessed_roots, &written_roots, &atomic_roots, &gscan)?;

        // 2b. Declare stage outputs (VertexOutput / FragmentOutput / direct return).
        self.setup_stage_outputs()?;

        // 3. Declare module globals (workgroup shared memory, function constants, constant LUTs).
        self.setup_module_globals(&atomic_roots)?;

        // 4. Analyze CFG and build structured control flow tree first so we only
        // allocate spill LocalVariables for values that escape their lexical scope.
        let cfg = CfgInfo::analyze(self.func)?;
        let tree = cfg.structurize(self.func);
        Self::collect_loop_headers(&tree, &mut self.loop_header_blocks);

        // 5. Collect PHIs, lexical-scope-escaping values, and allocas.
        self.prescan_ssa_and_allocas(&tree)?;

        // 6. Emit Naga statements into entry-point body.
        // Emit entry-point builtin adapters ONCE at the function entry so they dominate
        // all blocks including StateMachine switch cases and block-0 loops!
        let mut body = naga::Block::new();
        self.emit_entry_arg_adapters(&mut body)?;
        if self.entry_meta.stage == ShaderStageKind::Compute {
            if let Some(grid) = self.options.grid_size {
                if !self.has_barriers && !self.will_use_subgroups {
                    let gid = self.ensure_naga_builtin_arg(AirBuiltin::GlobalInvocationId)?;
                    let gconst = self.make_vec3_u32_const("grid_size_val", grid);
                    let cmp = self.emit_expr(
                        &mut body,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::GreaterEqual,
                            left: gid,
                            right: gconst,
                        },
                    );
                    let oob = self.emit_expr(
                        &mut body,
                        naga::Expression::Relational {
                            fun: naga::RelationalFunction::Any,
                            argument: cmp,
                        },
                    );
                    let mut ret_blk = naga::Block::new();
                    ret_blk.push(naga::Statement::Return { value: None }, naga::Span::UNDEFINED);
                    body.push(
                        naga::Statement::If {
                            condition: oob,
                            accept: ret_blk,
                            reject: naga::Block::new(),
                        },
                        naga::Span::UNDEFINED,
                    );
                }
            }
        }
        self.emit_nodes(&tree, &mut body)?;
        if let Some(slot_lv) = self.mma_slot_var {
            let mut init_blk = naga::Block::new();
            let slot_ptr = self.add_pre_emit(naga::Expression::LocalVariable(slot_lv));
            let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
            init_blk.push(
                naga::Statement::Store {
                    pointer: slot_ptr,
                    value: zero,
                },
                naga::Span::UNDEFINED,
            );
            init_blk.extend_block(body);
            body = init_blk;
        }
        if self.naga_fn.expressions.len() > MAX_NAGA_EXPRS {
            return Err(AirError::Lower(
                "emitted Naga expression budget exceeded".to_string(),
            ));
        }
        self.naga_fn.body = body;
        let opt_passes = crate::opt::OptPasses::resolve(self.options.opt_passes);
        crate::opt::optimize_function(&self.module, &mut self.naga_fn, opt_passes);
        self.compact_unused_local_vars();

        // 7. Attach entry point to Naga module.
        let ep = naga::EntryPoint {
            name: self.entry_point_name.clone(),
            stage: to_naga_stage(self.entry_meta.stage),
            early_depth_test: if self.entry_meta.early_fragment_tests {
                Some(naga::EarlyDepthTest::Force)
            } else {
                None
            },
            workgroup_size: if self.entry_meta.stage == ShaderStageKind::Compute {
                self.emitted_workgroup_size()
            } else {
                [0, 0, 0]
            },
            workgroup_size_overrides: None,
            function: std::mem::take(&mut self.naga_fn),
            mesh_info: None,
            task_payload: None,
            incoming_ray_payload: None,
        };
        self.module.entry_points.push(ep);
        Ok(())
    }

    /// Remove unreferenced `LocalVariable` declarations (such as dead allocas and PHIs
    /// left over after function-constant branch pruning) and remap `Expression::LocalVariable`.
    fn compact_unused_local_vars(&mut self) {
        let mut used: BTreeSet<naga::Handle<naga::LocalVariable>> = BTreeSet::new();
        for (_, expr) in self.naga_fn.expressions.iter() {
            if let naga::Expression::LocalVariable(lv) = *expr {
                used.insert(lv);
            }
        }
        if used.len() >= self.naga_fn.local_variables.len() {
            return;
        }
        let old_vars = std::mem::take(&mut self.naga_fn.local_variables);
        let mut remap: HashMap<
            naga::Handle<naga::LocalVariable>,
            naga::Handle<naga::LocalVariable>,
        > = HashMap::with_capacity(used.len());
        for (old_h, var) in old_vars.iter() {
            if used.contains(&old_h) {
                let new_h = self
                    .naga_fn
                    .local_variables
                    .append(var.clone(), naga::Span::UNDEFINED);
                remap.insert(old_h, new_h);
            }
        }
        for (_, expr) in self.naga_fn.expressions.iter_mut() {
            if let naga::Expression::LocalVariable(ref mut lv) = *expr {
                if let Some(&new_h) = remap.get(lv) {
                    *lv = new_h;
                }
            }
        }
    }

    /// Returns true when every GEP step (combined constant offset and every dynamic stride)
    /// is a multiple of 4 bytes, preserving 4-byte alignment of `base_id`.
    fn gep_steps_word_aligned(
        &self,
        base_id: ValueId,
        source_elem_ty: Option<TypeId>,
        indices: &[ValueId],
    ) -> bool {
        let mut probe_ty = match source_elem_ty {
            Some(t) => t,
            None => {
                let Ok(bv) = self.air.resolve_value(self.func, base_id) else {
                    return false;
                };
                match self.air.get_type(bv.ty) {
                    Ok(AirType::Pointer {
                        pointee: Some(pt), ..
                    }) => *pt,
                    _ => return false,
                }
            }
        };
        let mut acc_const: i64 = 0;
        for (step, &idx_val) in indices.iter().enumerate() {
            if step == 0 {
                let Ok((stride, _)) = self.air.type_layout(probe_ty, 0) else {
                    return false;
                };
                if let Some(cidx) = self.const_i64(idx_val) {
                    acc_const = acc_const.wrapping_add(cidx.wrapping_mul(stride as i64));
                } else if (stride & 3) != 0 {
                    return false;
                }
            } else {
                match self.air.get_type(probe_ty) {
                    Ok(AirType::Struct { .. }) => {
                        let Some(field_idx) = self.const_u32(idx_val) else {
                            return false;
                        };
                        let Ok((foff, fty)) = self.air.struct_field_offset(probe_ty, field_idx)
                        else {
                            return false;
                        };
                        acc_const = acc_const.wrapping_add(foff as i64);
                        probe_ty = fty;
                    }
                    Ok(AirType::Array { elem, .. } | AirType::Vector { elem, .. }) => {
                        let elem = *elem;
                        let Ok((stride, _)) = self.air.type_layout(elem, 0) else {
                            return false;
                        };
                        if let Some(cidx) = self.const_i64(idx_val) {
                            acc_const = acc_const.wrapping_add(cidx.wrapping_mul(stride as i64));
                        } else if (stride & 3) != 0 {
                            return false;
                        }
                        probe_ty = elem;
                    }
                    _ => return false,
                }
            }
        }
        (acc_const & 3) == 0
    }

    /// Evaluate the exact constant byte offset delta of a GEP when every index is a
    /// compile-time integer constant. Returns `None` if any index is dynamic or layout fails.
    fn try_const_gep_byte_offset(
        &self,
        base: ValueId,
        source_elem_ty: Option<TypeId>,
        indices: &[ValueId],
    ) -> Option<i64> {
        let mut probe_ty = match source_elem_ty {
            Some(ty) => ty,
            None => {
                let bv = self.air.resolve_value(self.func, base).ok()?;
                match self.air.get_type(bv.ty) {
                    Ok(AirType::Pointer {
                        pointee: Some(pt), ..
                    }) => *pt,
                    _ => return None,
                }
            }
        };
        let mut acc_const: i64 = 0;
        for (step, &idx_val) in indices.iter().enumerate() {
            if step == 0 {
                let (stride, _) = self.air.type_layout(probe_ty, 0).ok()?;
                let cidx = self.const_i64(idx_val)?;
                let delta = cidx.checked_mul(stride as i64)?;
                acc_const = acc_const.checked_add(delta)?;
            } else {
                match self.air.get_type(probe_ty) {
                    Ok(AirType::Struct { .. }) => {
                        let field_idx = self.const_u32(idx_val)?;
                        let (foff, fty) = self.air.struct_field_offset(probe_ty, field_idx).ok()?;
                        acc_const = acc_const.checked_add(foff as i64)?;
                        probe_ty = fty;
                    }
                    Ok(AirType::Array { elem, .. } | AirType::Vector { elem, .. }) => {
                        let elem = *elem;
                        let (stride, _) = self.air.type_layout(elem, 0).ok()?;
                        let cidx = self.const_i64(idx_val)?;
                        let delta = cidx.checked_mul(stride as i64)?;
                        acc_const = acc_const.checked_add(delta)?;
                        probe_ty = elem;
                    }
                    _ => return None,
                }
            }
        }
        Some(acc_const)
    }

    /// Identify read-only Metal `constant` (`addr_space == 2`) buffer parameters eligible for
    /// opt-in `AddressSpace::Immediate` promotion (`<= min(max_immediate_bytes, 256)` bytes,
    /// statically known in-bounds constant byte offsets, and no pointer escape).
    fn analyze_immediate_candidates(
        &self,
        accessed_roots: &BTreeSet<ValueId>,
        written_roots: &BTreeSet<ValueId>,
        atomic_roots: &BTreeSet<ValueId>,
    ) -> HashMap<ValueId, u32> {
        if self.options.max_immediate_bytes == 0 {
            return HashMap::new();
        }
        let max_bytes = self.options.max_immediate_bytes.min(MAX_IMMEDIATE_BYTES);
        let mut candidates: HashMap<ValueId, u32> = HashMap::new();

        for (i, arg_kind) in self.entry_meta.args.iter().enumerate() {
            let ShaderArgKind::Buffer(meta) = arg_kind else {
                continue;
            };
            let arg_val_id = self.func.arg_value_base + i;
            if meta.addr_space != 2
                || !accessed_roots.contains(&arg_val_id)
                || written_roots.contains(&arg_val_id)
                || atomic_roots.contains(&arg_val_id)
                || meta.is_writable
            {
                continue;
            }
            if let Some(pred_gv) = meta.fc_predicate_global {
                if self.is_fc_predicate_statically_false(pred_gv) {
                    continue;
                }
            }
            let raw_bytes = meta.buffer_size.filter(|&s| s > 0).or_else(|| {
                let param_ty = *self.func.param_tys.get(i)?;
                match self.air.get_type(param_ty) {
                    Ok(AirType::Pointer {
                        pointee: Some(pty), ..
                    }) => self
                        .air
                        .type_layout(*pty, 0)
                        .ok()
                        .map(|(sz, _)| sz)
                        .filter(|&s| s > 0),
                    _ => None,
                }
            });
            let Some(raw_bytes) = raw_bytes else {
                continue;
            };
            let Some(aligned_bytes) = raw_bytes.checked_add(3).map(|s| (s / 4) * 4) else {
                continue;
            };
            if aligned_bytes == 0 || aligned_bytes > max_bytes {
                continue;
            }
            candidates.insert(arg_val_id, aligned_bytes);
        }

        if candidates.is_empty() {
            return candidates;
        }

        let mut ptr_const_off: HashMap<ValueId, (ValueId, u32)> = candidates
            .keys()
            .map(|&root| (root, (root, 0u32)))
            .collect();
        let mut disqualified: BTreeSet<ValueId> = BTreeSet::new();

        for _pass in 0..16 {
            let mut changed = false;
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
                            if let Some(&(root, base_off)) = ptr_const_off.get(base) {
                                if disqualified.contains(&root) {
                                    continue;
                                }
                                let limit = candidates[&root];
                                let valid_off = self
                                    .try_const_gep_byte_offset(*base, *source_elem_ty, indices)
                                    .and_then(|d| u32::try_from(d).ok())
                                    .and_then(|d| base_off.checked_add(d))
                                    .filter(|&off| off <= limit);
                                if let Some(new_off) = valid_off {
                                    if ptr_const_off.insert(*result, (root, new_off))
                                        != Some((root, new_off))
                                    {
                                        changed = true;
                                    }
                                } else {
                                    disqualified.insert(root);
                                }
                            }
                        }
                        AirInst::Cast {
                            result,
                            op: CastOp::BitCast | CastOp::AddrSpaceCast,
                            operand,
                            ..
                        } => {
                            if let Some(&(root, off)) = ptr_const_off.get(operand) {
                                if !disqualified.contains(&root)
                                    && ptr_const_off.insert(*result, (root, off))
                                        != Some((root, off))
                                {
                                    changed = true;
                                }
                            }
                        }
                        AirInst::Cast { operand, .. } => {
                            if let Some(&(root, _)) = ptr_const_off.get(operand) {
                                disqualified.insert(root);
                            }
                        }
                        AirInst::Load { ty, ptr, .. } => {
                            if let Some(&(root, off)) = ptr_const_off.get(ptr) {
                                if disqualified.contains(&root) {
                                    continue;
                                }
                                let limit = candidates[&root];
                                let in_bounds = self
                                    .air
                                    .type_layout(*ty, 0)
                                    .ok()
                                    .and_then(|(sz, _)| off.checked_add(sz.max(1)))
                                    .and_then(|end| end.checked_add(3))
                                    .map(|end| (end / 4) * 4 <= limit)
                                    .unwrap_or(false);
                                if !in_bounds {
                                    disqualified.insert(root);
                                }
                            }
                        }
                        AirInst::Store { ptr, val, .. } => {
                            if let Some(&(root, _)) = ptr_const_off.get(ptr) {
                                disqualified.insert(root);
                            }
                            if let Some(&(root, _)) = ptr_const_off.get(val) {
                                disqualified.insert(root);
                            }
                        }
                        AirInst::AtomicRmw { ptr, .. } => {
                            if let Some(&(root, _)) = ptr_const_off.get(ptr) {
                                disqualified.insert(root);
                            }
                        }
                        AirInst::Phi { incoming, .. } => {
                            for &(v, _) in incoming {
                                if let Some(&(root, _)) = ptr_const_off.get(&v) {
                                    disqualified.insert(root);
                                }
                            }
                        }
                        AirInst::Select {
                            true_val,
                            false_val,
                            ..
                        } => {
                            if let Some(&(root, _)) = ptr_const_off.get(true_val) {
                                disqualified.insert(root);
                            }
                            if let Some(&(root, _)) = ptr_const_off.get(false_val) {
                                disqualified.insert(root);
                            }
                        }
                        AirInst::Call { args, .. } => {
                            for &a in args {
                                if let Some(&(root, _)) = ptr_const_off.get(&a) {
                                    disqualified.insert(root);
                                }
                            }
                        }
                        AirInst::Cmp { lhs, rhs, .. } => {
                            if let Some(&(root, _)) = ptr_const_off.get(lhs) {
                                disqualified.insert(root);
                            }
                            if let Some(&(root, _)) = ptr_const_off.get(rhs) {
                                disqualified.insert(root);
                            }
                        }
                        AirInst::Ret { val: Some(v) } => {
                            if let Some(&(root, _)) = ptr_const_off.get(v) {
                                disqualified.insert(root);
                            }
                        }
                        AirInst::Freeze { val, .. } => {
                            if let Some(&(root, _)) = ptr_const_off.get(val) {
                                disqualified.insert(root);
                            }
                        }
                        AirInst::InsertValue { elem, .. } | AirInst::InsertElement { elem, .. } => {
                            if let Some(&(root, _)) = ptr_const_off.get(elem) {
                                disqualified.insert(root);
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

        for root in disqualified {
            candidates.remove(&root);
        }
        candidates
    }

    /// Monotone fixed-point dataflow analysis proving which pointer ValueIds are
    /// guaranteed to be 4-byte aligned on every execution path.
    /// Lattice: `None` (top / null / undef) < `Some(true)` (4B aligned) < `Some(false)` (maybe unaligned).
    fn compute_ptr_align4(&self) -> BTreeSet<ValueId> {
        let join = |a: Option<bool>, b: Option<bool>| -> Option<bool> {
            match (a, b) {
                (None, x) | (x, None) => x,
                (Some(true), Some(true)) => Some(true),
                _ => Some(false),
            }
        };

        let mut state: HashMap<ValueId, Option<bool>> = HashMap::new();
        let mut alloca_ids: BTreeSet<ValueId> = BTreeSet::new();
        let mut ptr_parent: HashMap<ValueId, ValueId> = HashMap::new();

        // Roots guaranteed 4-byte aligned (all start at byte offset 0 of u32-array backing).
        for (i, &pty) in self.func.param_tys.iter().enumerate() {
            if matches!(self.air.get_type(pty), Ok(AirType::Pointer { .. })) {
                state.insert(self.func.arg_value_base + i, Some(true));
            }
        }
        for gv in &self.air.globals {
            state.insert(gv.value_id, Some(true));
        }
        for bb in &self.func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::Alloca { result, .. } => {
                        alloca_ids.insert(*result);
                        state.insert(*result, Some(true));
                    }
                    AirInst::Gep { result, base, .. } => {
                        ptr_parent.insert(*result, *base);
                    }
                    AirInst::Cast {
                        result,
                        op: CastOp::BitCast | CastOp::AddrSpaceCast,
                        operand,
                        ..
                    } => {
                        ptr_parent.insert(*result, *operand);
                    }
                    AirInst::Cast {
                        result,
                        op: CastOp::IntToPtr,
                        ..
                    } => {
                        state.insert(*result, Some(false));
                    }
                    AirInst::Call {
                        result: Some(res),
                        ty,
                        ..
                    }
                    | AirInst::ExtractValue {
                        result: res, ty, ..
                    } => {
                        if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                            state.insert(*res, Some(false));
                        }
                    }
                    _ => {}
                }
            }
        }

        let find_alloca_root = |mut cur: ValueId| -> Option<ValueId> {
            let mut seen = BTreeSet::new();
            while seen.insert(cur) {
                if alloca_ids.contains(&cur) {
                    return Some(cur);
                }
                if let Some(&p) = ptr_parent.get(&cur) {
                    cur = p;
                } else {
                    break;
                }
            }
            None
        };

        let mut alloca_stored_align: HashMap<ValueId, Option<bool>> = HashMap::new();
        let mod_len = self.air.module_values.len();
        let max_iters = (self.func.blocks.len() * 4).clamp(16, 256);

        for _ in 0..max_iters {
            let mut changed = false;

            // Constant GEPs and casts (module and function local).
            for (vid, v) in self
                .air
                .module_values
                .iter()
                .enumerate()
                .chain(
                    self.func
                        .local_values
                        .iter()
                        .enumerate()
                        .map(|(i, v)| (mod_len + i, v)),
                )
            {
                let next = match &v.kind {
                    AirValueKind::Const(AirConst::ConstGep {
                        source_elem_ty,
                        base,
                        indices,
                    }) => {
                        if self.gep_steps_word_aligned(*base, *source_elem_ty, indices) {
                            state.get(base).copied().flatten()
                        } else {
                            Some(false)
                        }
                    }
                    AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                        state.get(val).copied().flatten()
                    }
                    _ => continue,
                };
                let cur = state.get(&vid).copied().flatten();
                let merged = join(cur, next);
                if merged != cur {
                    state.insert(vid, merged);
                    changed = true;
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
                            let next =
                                if self.gep_steps_word_aligned(*base, *source_elem_ty, indices) {
                                    state.get(base).copied().flatten()
                                } else {
                                    Some(false)
                                };
                            let cur = state.get(result).copied().flatten();
                            let merged = join(cur, next);
                            if merged != cur {
                                state.insert(*result, merged);
                                changed = true;
                            }
                        }
                        AirInst::Cast {
                            result,
                            op: CastOp::BitCast | CastOp::AddrSpaceCast,
                            operand,
                            ..
                        } => {
                            let next = state.get(operand).copied().flatten();
                            let cur = state.get(result).copied().flatten();
                            let merged = join(cur, next);
                            if merged != cur {
                                state.insert(*result, merged);
                                changed = true;
                            }
                        }
                        AirInst::Select {
                            result,
                            ty,
                            true_val,
                            false_val,
                            ..
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                            let next = join(
                                state.get(true_val).copied().flatten(),
                                state.get(false_val).copied().flatten(),
                            );
                            let cur = state.get(result).copied().flatten();
                            let merged = join(cur, next);
                            if merged != cur {
                                state.insert(*result, merged);
                                changed = true;
                            }
                        }
                        AirInst::Phi {
                            result,
                            ty,
                            incoming,
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                            let mut acc = None;
                            for &(v, _) in incoming {
                                acc = join(acc, state.get(&v).copied().flatten());
                            }
                            let cur = state.get(result).copied().flatten();
                            let merged = join(cur, acc);
                            if merged != cur {
                                state.insert(*result, merged);
                                changed = true;
                            }
                        }
                        AirInst::Store { ptr, val, .. } => {
                            if let Ok(v) = self.air.resolve_value(self.func, *val) {
                                if matches!(self.air.get_type(v.ty), Ok(AirType::Pointer { .. })) {
                                    if let Some(root) = find_alloca_root(*ptr) {
                                        let cur = alloca_stored_align.get(&root).copied().flatten();
                                        let next = state.get(val).copied().flatten();
                                        let merged = join(cur, next);
                                        if merged != cur {
                                            alloca_stored_align.insert(root, merged);
                                            changed = true;
                                        }
                                    }
                                }
                            }
                        }
                        AirInst::Load {
                            result, ty, ptr, ..
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                            let next = if let Some(root) = find_alloca_root(*ptr) {
                                alloca_stored_align.get(&root).copied().flatten()
                            } else {
                                Some(false)
                            };
                            let cur = state.get(result).copied().flatten();
                            let merged = join(cur, next);
                            if merged != cur {
                                state.insert(*result, merged);
                                changed = true;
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

        state
            .into_iter()
            .filter_map(|(vid, st)| if st == Some(true) { Some(vid) } else { None })
            .collect()
    }

    /// Pre-scan which root pointer ValueIds (args / globals) receive stores or atomics.
    fn prescan_memory_usage(&self) -> (BTreeSet<ValueId>, BTreeSet<ValueId>, BTreeSet<ValueId>) {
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
        // Also walk both module-level and function-local constant GEPs/casts.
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
        let mod_val_count = self.air.module_values.len();
        for (li, v) in self.func.local_values.iter().enumerate() {
            let vid = mod_val_count + li;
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

        let mut accessed = BTreeSet::new();
        let mut written = BTreeSet::new();
        let mut atomic = BTreeSet::new();
        for bb in &self.func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::Load { ptr, .. } => {
                        for r in find_roots(*ptr) {
                            accessed.insert(r);
                        }
                    }
                    AirInst::Store { ptr, val, .. } => {
                        let subword = self
                            .air
                            .resolve_value(self.func, *val)
                            .ok()
                            .map(|v| self.type_has_subword_stores(v.ty, 0))
                            .unwrap_or(false);
                        for r in find_roots(*ptr) {
                            accessed.insert(r);
                            written.insert(r);
                            if subword {
                                atomic.insert(r);
                            }
                        }
                    }
                    AirInst::AtomicRmw { ptr, .. } => {
                        for r in find_roots(*ptr) {
                            accessed.insert(r);
                            written.insert(r);
                            atomic.insert(r);
                        }
                    }
                    AirInst::Call { callee, args, .. } => {
                        for &a in args {
                            for r in find_roots(a) {
                                accessed.insert(r);
                            }
                        }
                        if let Some(cname) = self.callee_name(*callee) {
                            if cname.starts_with("air.atomic.") && !args.is_empty() {
                                for r in find_roots(args[0]) {
                                    written.insert(r);
                                    atomic.insert(r);
                                }
                                if cname.contains(".cmpxchg.") && args.len() >= 2 {
                                    for r in find_roots(args[1]) {
                                        written.insert(r);
                                    }
                                }
                            } else if (cname.starts_with("llvm.memset")
                                || cname.starts_with("llvm.memcpy")
                                || cname.starts_with("llvm.memmove"))
                                && !args.is_empty()
                            {
                                // Only mark destination root atomic when sub-word byte writes can
                                // actually occur (unaligned destination or non-4B-multiple length).
                                // Aligned full-word copies/fills write complete 32-bit words and
                                // never need atomic read-modify-write masking.
                                let aligned_word_memop = self.ptr_align4.contains(&args[0])
                                    && args
                                        .get(2)
                                        .and_then(|&l| self.const_u32(l))
                                        .is_some_and(|len| (len & 3) == 0);
                                for r in find_roots(args[0]) {
                                    written.insert(r);
                                    if !aligned_word_memop {
                                        atomic.insert(r);
                                    }
                                }
                            }
                        }
                    }
                    AirInst::Cast {
                        op: CastOp::PtrToInt,
                        operand,
                        ..
                    } => {
                        for r in find_roots(*operand) {
                            accessed.insert(r);
                        }
                    }
                    _ => {}
                }
            }
        }
        (accessed, written, atomic)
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

    pub(crate) fn is_fc_predicate_statically_false(&self, pred_gv: ValueId) -> bool {
        let Some(fc) = self.fc_map.get(&pred_gv) else {
            return false;
        };
        if let Some(&fcv) = self.options.function_constants.get(&fc.spec_id) {
            match fcv {
                FunctionConstantValue::Bool(b) => !b,
                FunctionConstantValue::U32(u) => u == 0,
                FunctionConstantValue::I32(i) => i == 0,
                FunctionConstantValue::F32(f) => f == 0.0,
                FunctionConstantValue::U64(u) => u == 0,
                FunctionConstantValue::I64(i) => i == 0,
            }
        } else {
            !self.options.emit_overrides_for_unspecified
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn setup_single_buffer_arg(
        &mut self,
        arg_val_id: ValueId,
        meta: &KernelArgMeta,
        bind_group: u32,
        accessed_roots: &BTreeSet<ValueId>,
        written_roots: &BTreeSet<ValueId>,
        atomic_roots: &BTreeSet<ValueId>,
        used_slots: &mut BTreeSet<u32>,
        dyn_wg_counter: &mut u32,
    ) -> Result<(), AirError> {
        if let Some(pred_gv) = meta.fc_predicate_global {
            if let Some(fc) = self.fc_map.get(&pred_gv) {
                self.used_fc_ids.insert(fc.spec_id);
            }
            if self.is_fc_predicate_statically_false(pred_gv) {
                self.ptr_bases.insert(arg_val_id, PtrBase::DisabledFc);
                self.ptr_info.insert(
                    arg_val_id,
                    PtrInfo {
                        base: PtrBase::DisabledFc,
                        offset: ByteOffset::Const(0),
                    },
                );
                return Ok(());
            }
        }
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
                    name: Some(format!("tg_dyn_{}", *dyn_wg_counter)),
                    space: naga::AddressSpace::WorkGroup,
                    binding: None,
                    ty: arr_ty,
                    init: None,
                    memory_decorations: naga::MemoryDecorations::empty(),
                },
                naga::Span::UNDEFINED,
            );
            *dyn_wg_counter += 1;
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
            // Omit unreferenced Metal buffer arguments so shaders with dead scalar or
            // optional buffer parameters stay within WebGPU maxStorageBuffersPerShaderStage.
            if !accessed_roots.contains(&arg_val_id) {
                self.ptr_bases.insert(arg_val_id, PtrBase::DisabledFc);
                self.ptr_info.insert(
                    arg_val_id,
                    PtrInfo {
                        base: PtrBase::DisabledFc,
                        offset: ByteOffset::Const(0),
                    },
                );
                return Ok(());
            }
            // Opt-in promotion of a small read-only `constant` (`addr_space == 2`) buffer
            // into Naga `AddressSpace::Immediate` (max one immediate block per entry point).
            if self.immediate_buffer.is_none() {
                if let Some(&imm_bytes) = self.immediate_candidates.get(&arg_val_id) {
                    let num_words = imm_bytes / 4;
                    let members: Vec<naga::StructMember> = (0..num_words)
                        .map(|w| naga::StructMember {
                            name: Some(format!("w{w}")),
                            ty: self.ty_u32,
                            binding: None,
                            offset: w * 4,
                        })
                        .collect();
                    let imm_struct_ty = add_type(
                        &mut self.module,
                        naga::TypeInner::Struct {
                            members,
                            span: imm_bytes,
                        },
                        Some(format!("ImmediateBuf{}", meta.slot)),
                    );
                    let gv = self.module.global_variables.append(
                        naga::GlobalVariable {
                            name: Some(format!("imm_buf_{}", meta.slot)),
                            space: naga::AddressSpace::Immediate,
                            binding: None,
                            ty: imm_struct_ty,
                            init: None,
                            memory_decorations: naga::MemoryDecorations::empty(),
                        },
                        naga::Span::UNDEFINED,
                    );
                    self.used_capabilities |= naga::valid::Capabilities::IMMEDIATES;
                    self.immediate_buffer = Some(ImmediateBufferInfo {
                        slot: meta.slot,
                        size_bytes: imm_bytes,
                    });
                    let base = PtrBase::Immediate {
                        global: gv,
                        num_words,
                    };
                    self.ptr_bases.insert(arg_val_id, base);
                    self.ptr_info.insert(
                        arg_val_id,
                        PtrInfo {
                            base,
                            offset: ByteOffset::Const(0),
                        },
                    );
                    return Ok(());
                }
            }
            let is_atomic = atomic_roots.contains(&arg_val_id);
            let is_written = written_roots.contains(&arg_val_id);
            // Read-only storage buffers (`var<storage, read>`) are uniform in WGSL,
            // and WebGPU forbids read-write storage buffers in vertex shaders.
            let read_only = self.entry_meta.stage == ShaderStageKind::Vertex
                || (!is_atomic && !is_written && (meta.addr_space == 2 || !meta.is_writable));
            let access = if read_only {
                naga::StorageAccess::LOAD
            } else {
                naga::StorageAccess::LOAD | naga::StorageAccess::STORE
            };
            let arr_ty = if is_atomic && !read_only {
                self.ty_arr_atomic_u32_dyn
            } else {
                self.ty_arr_u32_dyn
            };
            let gv = self.module.global_variables.append(
                naga::GlobalVariable {
                    name: Some(format!("buf_{}", meta.slot)),
                    space: naga::AddressSpace::Storage { access },
                    binding: Some(naga::ResourceBinding {
                        group: bind_group,
                        binding: meta.slot,
                    }),
                    ty: arr_ty,
                    init: None,
                    memory_decorations: naga::MemoryDecorations::empty(),
                },
                naga::Span::UNDEFINED,
            );
            self.binding_infos.push(BufferBindingInfo {
                group: bind_group,
                binding: meta.slot,
                read_only,
                atomic: is_atomic && !read_only,
            });
            let base = PtrBase::Storage {
                global: gv,
                atomic: is_atomic && !read_only,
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
        Ok(())
    }

    fn make_vec3_u32_const(&mut self, name: &str, v: [u32; 3]) -> naga::Handle<naga::Expression> {
        let gx = self.module.global_expressions.append(
            naga::Expression::Literal(naga::Literal::U32(v[0])),
            naga::Span::UNDEFINED,
        );
        let gy = self.module.global_expressions.append(
            naga::Expression::Literal(naga::Literal::U32(v[1])),
            naga::Span::UNDEFINED,
        );
        let gz = self.module.global_expressions.append(
            naga::Expression::Literal(naga::Literal::U32(v[2])),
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
                name: Some(name.to_string()),
                ty: self.ty_vec3_u32,
                init: gvec,
            },
            naga::Span::UNDEFINED,
        );
        self.add_pre_emit(naga::Expression::Constant(c))
    }

    pub(crate) fn get_or_add_builtin(
        &mut self,
        builtin: AirBuiltin,
        param_ty: TypeId,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let baseline = self.options.effective_matrix_tier() == SubgroupMatrixTier::Baseline;
        let wg_total = self.options.workgroup_size[0]
            .saturating_mul(self.options.workgroup_size[1])
            .saturating_mul(self.options.workgroup_size[2]);
        let base_expr = match builtin {
            AirBuiltin::WorkgroupSize => {
                if self.options.local_size_spec_id_base != 0 {
                    self.ensure_naga_builtin_arg(AirBuiltin::WorkgroupSize)?
                } else {
                    // WGSL does not have `@builtin(workgroup_size)`; synthesize from compile options!
                    self.make_vec3_u32_const("workgroup_size_val", self.options.workgroup_size)
                }
            }
            AirBuiltin::GridSize => {
                if let Some(grid) = self.options.grid_size {
                    self.make_vec3_u32_const("grid_size_val", grid)
                } else {
                    // Synthesize `num_workgroups * workgroup_size` via `@builtin(num_workgroups)` later;
                    // store the `@builtin(num_workgroups)` handle here and scale at entry.
                    self.ensure_naga_builtin_arg(AirBuiltin::NumWorkgroups)?
                }
            }
            AirBuiltin::LocalInvocationId if self.flatten_workgroup_1d => {
                self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?
            }
            AirBuiltin::GlobalInvocationId if self.flatten_workgroup_1d => {
                let _ = self.ensure_naga_builtin_arg(AirBuiltin::WorkgroupId)?;
                self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?
            }
            AirBuiltin::QuadgroupLocalInvocationId | AirBuiltin::QuadgroupId => {
                self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?
            }
            AirBuiltin::QuadgroupSize => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(4)))
            }
            AirBuiltin::NumQuadgroups => {
                if self.options.local_size_spec_id_base != 0 {
                    self.ensure_naga_builtin_arg(AirBuiltin::WorkgroupSize)?
                } else {
                    let nq = wg_total.div_ceil(4).max(1);
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(nq)))
                }
            }
            AirBuiltin::SubgroupLocalInvocationId | AirBuiltin::SubgroupId if baseline => {
                self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?
            }
            AirBuiltin::SubgroupSize if baseline => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(32)))
            }
            AirBuiltin::NumSubgroups if baseline => {
                if self.options.local_size_spec_id_base != 0 {
                    self.ensure_naga_builtin_arg(AirBuiltin::WorkgroupSize)?
                } else {
                    let nsg = wg_total.div_ceil(32).max(1);
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(nsg)))
                }
            }
            other => self.ensure_naga_builtin_arg(other)?,
        };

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
        if let Some(expr) = self.ensure_graphics_builtin_arg(builtin)? {
            return Ok(expr);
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
            AirBuiltin::WorkgroupSize => (
                naga::BuiltIn::WorkGroupSize,
                self.ty_vec3_u32,
                "workgroup_size",
            ),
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
            _ => {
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
                        AirType::Float | AirType::Half | AirType::BFloat => {
                            (self.ty_f32, naga::Literal::F32(0.0))
                        }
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
            if refs.insert(v) {
                work.push(v);
            }
        };
        for bb in &self.func.blocks {
            for inst in &bb.insts {
                for_each_inst_operand(inst, &mut push_val);
            }
        }
        while let Some(v) = work.pop() {
            let Ok(air_val) = self.air.resolve_value(self.func, v) else {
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
        refs.retain(|&v| v < self.air.module_values.len());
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
            // Propagate through module-level and function-local ConstGep / ConstCast.
            let mod_len = self.air.module_values.len();
            for (idx, v) in self
                .air
                .module_values
                .iter()
                .enumerate()
                .chain(self.func.local_values.iter().enumerate().map(|(i, v)| (mod_len + i, v)))
            {
                let vid = idx;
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
                        word_aligned: self.ptr_align4.contains(&res),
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
            if all_phis.contains(&vid)
                || self.spill_vars.contains_key(&vid)
                || self.is_ray_intersect_def(vid)
            {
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
                            word_aligned: self.ptr_align4.contains(&vid),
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

    fn is_emulated_subgroup_inst(&self, inst: &AirInst) -> bool {
        if !self.has_emulated_subgroups {
            return false;
        }
        if let AirInst::Call { callee, .. } = inst {
            if let Some(cname) = self.callee_name(*callee) {
                return cname.starts_with("air.simd_") || cname.starts_with("air.quad_");
            }
        }
        false
    }

    fn block_contains_emulated_subgroup(&self, bi: BlockId) -> bool {
        if !self.has_emulated_subgroups {
            return false;
        }
        self.func.blocks[bi]
            .insts
            .iter()
            .any(|inst| self.is_emulated_subgroup_inst(inst))
    }

    fn node_contains_emulated_subgroup(&self, node: &StructuredNode) -> bool {
        if !self.has_emulated_subgroups {
            return false;
        }
        match node {
            StructuredNode::BasicBlock(bi) => self.block_contains_emulated_subgroup(*bi),
            StructuredNode::If {
                then_body,
                else_body,
                ..
            } => {
                self.nodes_contain_emulated_subgroup(then_body)
                    || self.nodes_contain_emulated_subgroup(else_body)
            }
            StructuredNode::Switch {
                cases,
                default_body,
                ..
            } => {
                cases
                    .iter()
                    .any(|(_, b)| self.nodes_contain_emulated_subgroup(b))
                    || self.nodes_contain_emulated_subgroup(default_body)
            }
            StructuredNode::Loop { body, .. } => self.nodes_contain_emulated_subgroup(body),
            StructuredNode::StateMachine { blocks, .. } => blocks
                .iter()
                .any(|&bi| self.block_contains_emulated_subgroup(bi)),
            StructuredNode::PhiEdge { .. }
            | StructuredNode::Break
            | StructuredNode::Continue
            | StructuredNode::Return(_) => false,
        }
    }

    fn nodes_contain_emulated_subgroup(&self, nodes: &[StructuredNode]) -> bool {
        self.has_emulated_subgroups
            && nodes.iter().any(|n| self.node_contains_emulated_subgroup(n))
    }

    fn node_contains_outer_jump(node: &StructuredNode, inside_nested_loop: bool) -> bool {
        match node {
            StructuredNode::Return(_) => true,
            StructuredNode::Break | StructuredNode::Continue => !inside_nested_loop,
            StructuredNode::If {
                then_body,
                else_body,
                ..
            } => {
                then_body
                    .iter()
                    .any(|n| Self::node_contains_outer_jump(n, inside_nested_loop))
                    || else_body
                        .iter()
                        .any(|n| Self::node_contains_outer_jump(n, inside_nested_loop))
            }
            StructuredNode::Switch {
                cases,
                default_body,
                ..
            } => {
                cases.iter().any(|(_, b)| {
                    b.iter()
                        .any(|n| Self::node_contains_outer_jump(n, inside_nested_loop))
                }) || default_body
                    .iter()
                    .any(|n| Self::node_contains_outer_jump(n, inside_nested_loop))
            }
            StructuredNode::Loop { body, .. } => body
                .iter()
                .any(|n| Self::node_contains_outer_jump(n, true)),
            StructuredNode::BasicBlock(_)
            | StructuredNode::PhiEdge { .. }
            | StructuredNode::StateMachine { .. } => false,
        }
    }

    fn collect_loop_headers(nodes: &[StructuredNode], out: &mut BTreeSet<BlockId>) {
        for node in nodes {
            match node {
                StructuredNode::Loop { header, body } => {
                    out.insert(*header);
                    Self::collect_loop_headers(body, out);
                }
                StructuredNode::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    Self::collect_loop_headers(then_body, out);
                    Self::collect_loop_headers(else_body, out);
                }
                StructuredNode::Switch {
                    cases,
                    default_body,
                    ..
                } => {
                    for (_, b) in cases {
                        Self::collect_loop_headers(b, out);
                    }
                    Self::collect_loop_headers(default_body, out);
                }
                _ => {}
            }
        }
    }

    fn collect_node_blocks(nodes: &[StructuredNode], out: &mut BTreeSet<BlockId>) {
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
                    Self::collect_node_blocks(then_body, out);
                    Self::collect_node_blocks(else_body, out);
                }
                StructuredNode::Switch {
                    cases,
                    default_body,
                    ..
                } => {
                    for (_, b) in cases {
                        Self::collect_node_blocks(b, out);
                    }
                    Self::collect_node_blocks(default_body, out);
                }
                StructuredNode::Loop { header, body } => {
                    out.insert(*header);
                    Self::collect_node_blocks(body, out);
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

    /// Conservative AIR-level workgroup uniformity check matching W3C WGSL Section 14.3:
    /// constants, function constants, workgroup-uniform builtins, read-only non-atomic storage
    /// loads at uniform addresses, and pure operations on uniform operands are uniform.
    fn is_air_value_workgroup_uniform(&self, vid: ValueId, depth: u32) -> bool {
        if depth > MAX_RECURSION_DEPTH {
            return false;
        }
        let Ok(val) = self.air.resolve_value(self.func, vid) else {
            return false;
        };
        match val.kind {
            AirValueKind::Const(_) | AirValueKind::Global(_) | AirValueKind::Function(_) => true,
            AirValueKind::Arg(arg_idx) => match self.entry_meta.args.get(arg_idx) {
                Some(ShaderArgKind::Builtin(
                    AirBuiltin::WorkgroupId
                    | AirBuiltin::NumWorkgroups
                    | AirBuiltin::WorkgroupSize
                    | AirBuiltin::GridSize
                    | AirBuiltin::SubgroupSize
                    | AirBuiltin::NumSubgroups
                    | AirBuiltin::QuadgroupSize
                    | AirBuiltin::NumQuadgroups
                    | AirBuiltin::BaseVertex
                    | AirBuiltin::BaseInstance,
                ))
                | Some(
                    ShaderArgKind::Buffer(_)
                    | ShaderArgKind::Texture(_)
                    | ShaderArgKind::Sampler(_)
                    | ShaderArgKind::AccelerationStructure(_)
                    | ShaderArgKind::Unused,
                )
                | None => true,
                Some(
                    ShaderArgKind::VertexInput(_)
                    | ShaderArgKind::FragmentInput(_)
                    | ShaderArgKind::RenderTargetInput { .. }
                    | ShaderArgKind::Builtin(
                        AirBuiltin::LocalInvocationId
                        | AirBuiltin::LocalInvocationIndex
                        | AirBuiltin::GlobalInvocationId
                        | AirBuiltin::SubgroupLocalInvocationId
                        | AirBuiltin::SubgroupId
                        | AirBuiltin::QuadgroupLocalInvocationId
                        | AirBuiltin::QuadgroupId
                        | AirBuiltin::VertexId
                        | AirBuiltin::InstanceId
                        | AirBuiltin::Position
                        | AirBuiltin::FrontFacing
                        | AirBuiltin::SampleId
                        | AirBuiltin::PointCoord
                        | AirBuiltin::RenderTargetArrayIndex,
                    ),
                ) => false,
            },
            AirValueKind::Inst => {
                let Some(&(bi, ii)) = self.val_def_inst.get(&vid) else {
                    return false;
                };
                match &self.func.blocks[bi].insts[ii] {
                    AirInst::BinOp { lhs, rhs, .. } | AirInst::Cmp { lhs, rhs, .. } => {
                        self.is_air_value_workgroup_uniform(*lhs, depth + 1)
                            && self.is_air_value_workgroup_uniform(*rhs, depth + 1)
                    }
                    AirInst::UnOp { operand, .. } | AirInst::Cast { operand, .. } => {
                        self.is_air_value_workgroup_uniform(*operand, depth + 1)
                    }
                    AirInst::Freeze { val, .. } => {
                        self.is_air_value_workgroup_uniform(*val, depth + 1)
                    }
                    AirInst::Select {
                        cond,
                        true_val,
                        false_val,
                        ..
                    } => {
                        self.is_air_value_workgroup_uniform(*cond, depth + 1)
                            && self.is_air_value_workgroup_uniform(*true_val, depth + 1)
                            && self.is_air_value_workgroup_uniform(*false_val, depth + 1)
                    }
                    AirInst::ExtractElement { vec, index, .. } => {
                        self.is_air_value_workgroup_uniform(*vec, depth + 1)
                            && self.is_air_value_workgroup_uniform(*index, depth + 1)
                    }
                    AirInst::InsertElement {
                        vec, elem, index, ..
                    } => {
                        self.is_air_value_workgroup_uniform(*vec, depth + 1)
                            && self.is_air_value_workgroup_uniform(*elem, depth + 1)
                            && self.is_air_value_workgroup_uniform(*index, depth + 1)
                    }
                    AirInst::ShuffleVector { v1, v2, .. } => {
                        self.is_air_value_workgroup_uniform(*v1, depth + 1)
                            && self.is_air_value_workgroup_uniform(*v2, depth + 1)
                    }
                    AirInst::ExtractValue { agg, .. } => {
                        self.is_air_value_workgroup_uniform(*agg, depth + 1)
                    }
                    AirInst::InsertValue { agg, elem, .. } => {
                        self.is_air_value_workgroup_uniform(*agg, depth + 1)
                            && self.is_air_value_workgroup_uniform(*elem, depth + 1)
                    }
                    AirInst::Gep { base, indices, .. } => {
                        self.is_air_value_workgroup_uniform(*base, depth + 1)
                            && indices
                                .iter()
                                .all(|&idx| self.is_air_value_workgroup_uniform(idx, depth + 1))
                    }
                    AirInst::Load { ptr, .. } => match self.ptr_bases.get(ptr).copied() {
                        Some(PtrBase::Storage {
                            read_only: true,
                            atomic: false,
                            ..
                        })
                        | Some(PtrBase::Immediate { .. })
                        | Some(PtrBase::PrivateConst { .. }) => {
                            self.is_air_value_workgroup_uniform(*ptr, depth + 1)
                        }
                        _ => false,
                    },
                    AirInst::Call { callee, args, .. } => {
                        let Some(cname) = self.callee_name(*callee) else {
                            return false;
                        };
                        if cname == "air.get_simdgroup_size"
                            || cname.starts_with("air.get_simdgroup_size.")
                        {
                            return true;
                        }
                        if cname.starts_with("air.simd_")
                            || cname.starts_with("air.quad_")
                            || cname.starts_with("air.atomic.")
                            || cname.starts_with("air.simdgroup_matrix_")
                        {
                            return false;
                        }
                        args.iter()
                            .all(|&a| self.is_air_value_workgroup_uniform(a, depth + 1))
                    }
                    _ => false,
                }
            }
            AirValueKind::ForwardRef => false,
        }
    }

    fn is_plain_pred_chunk_node(
        &self,
        node: &StructuredNode,
        branch_blocks: &BTreeSet<BlockId>,
        in_pred_loop: bool,
    ) -> bool {
        if self.node_contains_emulated_subgroup(node)
            || Self::node_contains_outer_jump(node, false)
        {
            return false;
        }
        match node {
            StructuredNode::PhiEdge { to, .. } => !branch_blocks.contains(to),
            StructuredNode::BasicBlock(_) => !in_pred_loop,
            StructuredNode::If { .. }
            | StructuredNode::Switch { .. }
            | StructuredNode::Loop { .. }
            | StructuredNode::StateMachine { .. } => true,
            StructuredNode::Break | StructuredNode::Continue | StructuredNode::Return(_) => false,
        }
    }

    fn collect_needed_spills(
        &mut self,
        nodes: &[StructuredNode],
        def_block: &HashMap<ValueId, BlockId>,
        scopes: &mut Vec<BTreeSet<ValueId>>,
    ) {
        self.collect_needed_spills_inner(nodes, def_block, scopes, None, false);
    }

    fn collect_needed_spills_inner(
        &mut self,
        nodes: &[StructuredNode],
        def_block: &HashMap<ValueId, BlockId>,
        scopes: &mut Vec<BTreeSet<ValueId>>,
        pred_branch_blocks: Option<&BTreeSet<BlockId>>,
        in_pred_loop: bool,
    ) {
        let is_in_scope = |v: ValueId, scopes: &[BTreeSet<ValueId>]| -> bool {
            scopes.iter().rev().any(|s| s.contains(&v))
        };
        let mut idx = 0usize;
        while idx < nodes.len() {
            if let Some(bset) = pred_branch_blocks {
                if self.is_plain_pred_chunk_node(&nodes[idx], bset, in_pred_loop) {
                    let start = idx;
                    idx += 1;
                    while idx < nodes.len()
                        && self.is_plain_pred_chunk_node(&nodes[idx], bset, in_pred_loop)
                    {
                        idx += 1;
                    }
                    scopes.push(BTreeSet::new());
                    self.collect_needed_spills_inner(
                        &nodes[start..idx],
                        def_block,
                        scopes,
                        None,
                        false,
                    );
                    scopes.pop();
                    continue;
                }
            }
            let node = &nodes[idx];
            idx += 1;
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
                    let has_sub = self.nodes_contain_emulated_subgroup(then_body)
                        || self.nodes_contain_emulated_subgroup(else_body);
                    let pred_this_if =
                        has_sub && !self.is_air_value_workgroup_uniform(*cond_val, 0);
                    if pred_this_if {
                        for branch in [then_body, else_body] {
                            if branch.is_empty() {
                                continue;
                            }
                            scopes.push(BTreeSet::new());
                            if self.nodes_contain_emulated_subgroup(branch) {
                                let mut sub_bset = BTreeSet::new();
                                Self::collect_node_blocks(branch, &mut sub_bset);
                                self.collect_needed_spills_inner(
                                    branch,
                                    def_block,
                                    scopes,
                                    Some(&sub_bset),
                                    in_pred_loop,
                                );
                            } else {
                                self.collect_needed_spills_inner(
                                    branch, def_block, scopes, None, false,
                                );
                            }
                            scopes.pop();
                        }
                    } else {
                        scopes.push(BTreeSet::new());
                        self.collect_needed_spills_inner(
                            then_body,
                            def_block,
                            scopes,
                            pred_branch_blocks,
                            in_pred_loop,
                        );
                        scopes.pop();
                        scopes.push(BTreeSet::new());
                        self.collect_needed_spills_inner(
                            else_body,
                            def_block,
                            scopes,
                            pred_branch_blocks,
                            in_pred_loop,
                        );
                        scopes.pop();
                    }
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
                        self.collect_needed_spills_inner(
                            body,
                            def_block,
                            scopes,
                            pred_branch_blocks,
                            in_pred_loop,
                        );
                        scopes.pop();
                    }
                    scopes.push(BTreeSet::new());
                    self.collect_needed_spills_inner(
                        default_body,
                        def_block,
                        scopes,
                        pred_branch_blocks,
                        in_pred_loop,
                    );
                    scopes.pop();
                }
                StructuredNode::Loop { body, .. } => {
                    scopes.push(BTreeSet::new());
                    self.collect_needed_spills_inner(
                        body,
                        def_block,
                        scopes,
                        pred_branch_blocks,
                        pred_branch_blocks.is_some(),
                    );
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
                StructuredNode::Return(Some(v)) => {
                    if def_block.contains_key(v) && !is_in_scope(*v, scopes) {
                        self.cross_block_vals.insert(*v);
                    }
                }
                StructuredNode::Break | StructuredNode::Continue | StructuredNode::Return(None) => {}
            }
        }
    }

    fn emit_predicated_if(
        &mut self,
        cond: naga::Handle<naga::Expression>,
        then_body: &[StructuredNode],
        else_body: &[StructuredNode],
        outer_pred: Option<naga::Handle<naga::Expression>>,
        in_pred_loop: bool,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        self.const_spill_vals.clear();
        let cond = self.coerce_to_bool_scalar(cond, out);
        let then_pred = if let Some(outer) = outer_pred {
            if then_body.is_empty() {
                None
            } else {
                Some(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: outer,
                        right: cond,
                    },
                ))
            }
        } else if then_body.is_empty() {
            None
        } else {
            Some(cond)
        };
        let else_pred = if else_body.is_empty() {
            None
        } else {
            let not_c = self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::LogicalNot,
                    expr: cond,
                },
            );
            if let Some(outer) = outer_pred {
                Some(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: outer,
                        right: not_c,
                    },
                ))
            } else {
                Some(not_c)
            }
        };

        for (branch, branch_pred) in [(then_body, then_pred), (else_body, else_pred)] {
            let Some(pred) = branch_pred else {
                continue;
            };
            if self.nodes_contain_emulated_subgroup(branch) {
                let mut bset = BTreeSet::new();
                Self::collect_node_blocks(branch, &mut bset);
                let prev_pred = self.active_pred;
                self.active_pred = Some(pred);
                self.push_scope();
                self.emit_nodes_predicated(branch, pred, &bset, in_pred_loop, out)?;
                self.pop_scope();
                self.active_pred = prev_pred;
            } else {
                let mut accept = naga::Block::new();
                self.push_scope();
                self.emit_nodes(branch, &mut accept)?;
                self.pop_scope();
                if !accept.is_empty() {
                    out.push(
                        naga::Statement::If {
                            condition: pred,
                            accept,
                            reject: naga::Block::new(),
                        },
                        naga::Span::UNDEFINED,
                    );
                }
            }
        }
        self.const_spill_vals.clear();
        Ok(())
    }

    fn emit_nodes_predicated(
        &mut self,
        nodes: &[StructuredNode],
        pred: naga::Handle<naga::Expression>,
        branch_blocks: &BTreeSet<BlockId>,
        in_pred_loop: bool,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        let mut idx = 0usize;
        while idx < nodes.len() {
            if self.is_plain_pred_chunk_node(&nodes[idx], branch_blocks, in_pred_loop) {
                let start = idx;
                idx += 1;
                while idx < nodes.len()
                    && self.is_plain_pred_chunk_node(&nodes[idx], branch_blocks, in_pred_loop)
                {
                    idx += 1;
                }
                let mut guarded = naga::Block::new();
                self.push_scope();
                self.emit_nodes(&nodes[start..idx], &mut guarded)?;
                self.pop_scope();
                if !guarded.is_empty() {
                    out.push(
                        naga::Statement::If {
                            condition: pred,
                            accept: guarded,
                            reject: naga::Block::new(),
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                continue;
            }
            let node = &nodes[idx];
            idx += 1;
            match node {
                StructuredNode::BasicBlock(bi) => {
                    self.emit_basic_block_predicated(*bi, pred, out)?;
                }
                StructuredNode::PhiEdge { from, to } => {
                    // Internal branch PHIs (such as loop induction counters) execute
                    // unconditionally so all lanes remain workgroup-uniform through barriers.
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
                        self.emit_nodes_predicated(chosen, pred, branch_blocks, in_pred_loop, out)?;
                    } else if (self.nodes_contain_emulated_subgroup(then_body)
                        || self.nodes_contain_emulated_subgroup(else_body))
                        && !self.is_air_value_workgroup_uniform(*cond_val, 0)
                    {
                        self.emit_predicated_if(
                            cond,
                            then_body,
                            else_body,
                            Some(pred),
                            in_pred_loop,
                            out,
                        )?;
                    } else {
                        let mut accept = naga::Block::new();
                        self.push_scope();
                        self.emit_nodes_predicated(
                            then_body,
                            pred,
                            branch_blocks,
                            in_pred_loop,
                            &mut accept,
                        )?;
                        self.pop_scope();

                        let mut reject = naga::Block::new();
                        self.push_scope();
                        self.emit_nodes_predicated(
                            else_body,
                            pred,
                            branch_blocks,
                            in_pred_loop,
                            &mut reject,
                        )?;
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
                        self.emit_nodes_predicated(
                            chosen,
                            pred,
                            branch_blocks,
                            in_pred_loop,
                            out,
                        )?;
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
                        self.emit_nodes_predicated(
                            body_nodes,
                            pred,
                            branch_blocks,
                            in_pred_loop,
                            &mut cblk,
                        )?;
                        self.pop_scope();
                        naga_cases.push(naga::SwitchCase {
                            value: naga::SwitchValue::U32(dedup_vals[dedup_vals.len() - 1]),
                            body: cblk,
                            fall_through: false,
                        });
                    }
                    let mut dblk = naga::Block::new();
                    self.push_scope();
                    self.emit_nodes_predicated(
                        default_body,
                        pred,
                        branch_blocks,
                        in_pred_loop,
                        &mut dblk,
                    )?;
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
                    self.emit_nodes_predicated(body, pred, branch_blocks, true, &mut loop_body)?;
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
                StructuredNode::Return(ret_val) => {
                    self.emit_stage_return(*ret_val, out)?;
                }
                StructuredNode::StateMachine { entry, blocks } => {
                    self.emit_state_machine(*entry, blocks, out)?;
                }
            }
        }
        Ok(())
    }

    fn emit_basic_block_predicated(
        &mut self,
        bi: BlockId,
        pred: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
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
            let is_void_side_effect = match inst {
                AirInst::Store { .. } => true,
                AirInst::Call {
                    callee,
                    result: None,
                    ..
                } => self.callee_name(*callee).is_some_and(|c| {
                    c.starts_with("llvm.memcpy.")
                        || c.starts_with("llvm.memmove.")
                        || c.starts_with("llvm.memset.")
                        || c.starts_with("air.atomic.")
                }),
                _ => false,
            };
            if is_void_side_effect {
                let mut guarded = naga::Block::new();
                self.emit_inst(inst, &mut guarded)?;
                out.push(
                    naga::Statement::If {
                        condition: pred,
                        accept: guarded,
                        reject: naga::Block::new(),
                    },
                    naga::Span::UNDEFINED,
                );
                continue;
            }
            let valued_atomic = match inst {
                AirInst::AtomicRmw { result, ty, .. } => Some((*result, *ty)),
                AirInst::Call {
                    callee,
                    result: Some(res),
                    ty,
                    ..
                } if self
                    .callee_name(*callee)
                    .is_some_and(|c| c.starts_with("air.atomic.")) =>
                {
                    Some((*res, *ty))
                }
                _ => None,
            };
            if let Some((res_id, ty_id)) = valued_atomic {
                let nty = self.lower_value_type(ty_id)?;
                let tmp = self.naga_fn.local_variables.append(
                    naga::LocalVariable {
                        name: Some(format!("_pred_atom_{res_id}")),
                        ty: nty,
                        init: None,
                    },
                    naga::Span::UNDEFINED,
                );
                let tmp_ptr = self.add_pre_emit(naga::Expression::LocalVariable(tmp));
                let mut guarded = naga::Block::new();
                self.push_scope();
                self.emit_inst(inst, &mut guarded)?;
                let val_expr = self.eval_value(res_id, &mut guarded)?;
                guarded.push(
                    naga::Statement::Store {
                        pointer: tmp_ptr,
                        value: val_expr,
                    },
                    naga::Span::UNDEFINED,
                );
                self.pop_scope();
                out.push(
                    naga::Statement::If {
                        condition: pred,
                        accept: guarded,
                        reject: naga::Block::new(),
                    },
                    naga::Span::UNDEFINED,
                );
                let loaded = self.emit_expr(out, naga::Expression::Load { pointer: tmp_ptr });
                self.bind_val(res_id, loaded, out);
                continue;
            }
            self.emit_inst(inst, out)?;
        }
        Ok(())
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
                    } else if self.has_emulated_subgroups
                        && (self.nodes_contain_emulated_subgroup(then_body)
                            || self.nodes_contain_emulated_subgroup(else_body))
                        && !self.is_air_value_workgroup_uniform(*cond_val, 0)
                    {
                        self.emit_predicated_if(cond, then_body, else_body, None, false, out)?;
                    } else {
                        let saved_consts = self.const_spill_vals.clone();
                        let mut accept = naga::Block::new();
                        self.push_scope();
                        self.emit_nodes(then_body, &mut accept)?;
                        self.pop_scope();
                        let then_consts = self.const_spill_vals.clone();

                        self.const_spill_vals = saved_consts;
                        let mut reject = naga::Block::new();
                        self.push_scope();
                        self.emit_nodes(else_body, &mut reject)?;
                        self.pop_scope();
                        let else_consts = std::mem::take(&mut self.const_spill_vals);
                        for (lv, lit) in then_consts {
                            if else_consts.get(&lv) == Some(&lit) {
                                self.const_spill_vals.insert(lv, lit);
                            }
                        }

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
                    self.const_spill_vals.clear();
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
                        self.const_spill_vals.clear();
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
                    self.const_spill_vals.clear();
                    self.push_scope();
                    self.emit_nodes(default_body, &mut dblk)?;
                    self.pop_scope();
                    self.const_spill_vals.clear();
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
                    self.const_spill_vals.clear();
                    let mut loop_body = naga::Block::new();
                    self.push_scope();
                    self.emit_nodes(body, &mut loop_body)?;
                    self.pop_scope();
                    self.const_spill_vals.clear();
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
                StructuredNode::Return(ret_val) => {
                    self.emit_stage_return(*ret_val, out)?;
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
        self.const_spill_vals.clear();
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
        let ret_var = self.stage_return_plan.as_ref().map(|plan| {
            self.naga_fn.local_variables.append(
                naga::LocalVariable {
                    name: Some("_air_ret".to_string()),
                    ty: plan.ret_ty,
                    init: None,
                },
                naga::Span::UNDEFINED,
            )
        });

        let pc_ptr = self.add_pre_emit(naga::Expression::LocalVariable(pc_var));
        let done_ptr = self.add_pre_emit(naga::Expression::LocalVariable(done_var));
        let ret_ptr = ret_var.map(|rv| self.add_pre_emit(naga::Expression::LocalVariable(rv)));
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
                Some(AirInst::Ret { val }) => {
                    if let (Some(rp), Some(plan)) = (ret_ptr, self.stage_return_plan.clone()) {
                        let packed = self.pack_stage_return_value(&plan, *val, &mut cblk)?;
                        cblk.push(
                            naga::Statement::Store {
                                pointer: rp,
                                value: packed,
                            },
                            naga::Span::UNDEFINED,
                        );
                    }
                    let t = self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(true)));
                    cblk.push(
                        naga::Statement::Store {
                            pointer: done_ptr,
                            value: t,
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
        if let Some(rp) = ret_ptr {
            let rv = self.emit_expr(out, naga::Expression::Load { pointer: rp });
            out.push(
                naga::Statement::Return { value: Some(rv) },
                naga::Span::UNDEFINED,
            );
        }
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
                    let off_expr = if ppv.word_aligned {
                        self.offset_to_word_u32_expr(pinfo.offset, out)
                    } else {
                        self.offset_to_u32_expr(pinfo.offset, out)
                    };
                    pending.push(PendingPhi::Ptr(ppv.offset_var, off_expr));
                }
            } else if let Some(&lv) = self.spill_vars.get(&res_id) {
                let rhs = self.eval_value(src_val, out)?;
                pending.push(PendingPhi::Value(lv, rhs));
            }
        }
        for p in pending {
            match p {
                PendingPhi::Value(lv, rhs) => {
                    let ptr = self.add_pre_emit(naga::Expression::LocalVariable(lv));
                    out.push(
                        naga::Statement::Store {
                            pointer: ptr,
                            value: rhs,
                        },
                        naga::Span::UNDEFINED,
                    );
                    if !self.in_state_machine && self.active_pred.is_none() {
                        if let Some(lit) = self.try_extract_scalar_const_lit(rhs) {
                            self.const_spill_vals.insert(lv, lit);
                        } else {
                            self.const_spill_vals.remove(&lv);
                        }
                    } else {
                        self.const_spill_vals.remove(&lv);
                    }
                }
                PendingPhi::Ptr(lv, rhs) => {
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
        self.cur_block = bi;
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

    fn reconstruct_local_id_from_index(
        &mut self,
        local_idx: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let wx_u = self.options.workgroup_size[0];
        let wy_u = self.options.workgroup_size[1];
        let wxy_u = wx_u.saturating_mul(wy_u);
        let wx = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(wx_u)));
        let wy = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(wy_u)));
        let wxy = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(wxy_u)));
        let lx = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Modulo,
                left: local_idx,
                right: wx,
            },
        );
        let div_x = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Divide,
                left: local_idx,
                right: wx,
            },
        );
        let ly = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Modulo,
                left: div_x,
                right: wy,
            },
        );
        let lz = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Divide,
                left: local_idx,
                right: wxy,
            },
        );
        self.emit_expr(
            out,
            naga::Expression::Compose {
                ty: self.ty_vec3_u32,
                components: vec![lx, ly, lz],
            },
        )
    }

    fn emit_wg_group_count(
        &mut self,
        wg: naga::Handle<naga::Expression>,
        round_bias: u32,
        shift: u32,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let wx = self.emit_expr(
            out,
            naga::Expression::AccessIndex {
                base: wg,
                index: 0,
            },
        );
        let wy = self.emit_expr(
            out,
            naga::Expression::AccessIndex {
                base: wg,
                index: 1,
            },
        );
        let wz = self.emit_expr(
            out,
            naga::Expression::AccessIndex {
                base: wg,
                index: 2,
            },
        );
        let wxy = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Multiply,
                left: wx,
                right: wy,
            },
        );
        let total = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Multiply,
                left: wxy,
                right: wz,
            },
        );
        let bias = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(round_bias)));
        let numer = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: total,
                right: bias,
            },
        );
        let sh = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(shift)));
        self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: numer,
                right: sh,
            },
        )
    }

    fn emit_entry_arg_adapters(&mut self, out: &mut naga::Block) -> Result<(), AirError> {
        let pending_colors = std::mem::take(&mut self.pending_color_inputs);
        if !pending_colors.is_empty() {
            let ty_i32 = add_type(
                &mut self.module,
                naga::TypeInner::Scalar(naga::Scalar::I32),
                None,
            );
            let ty_vec2_i32 = add_type(
                &mut self.module,
                naga::TypeInner::Vector {
                    size: naga::VectorSize::Bi,
                    scalar: naga::Scalar::I32,
                },
                None,
            );
            let zero_i32 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::I32(0)));
            let coord_zero = self.add_pre_emit(naga::Expression::ZeroValue(ty_vec2_i32));
            let _ = ty_i32;
            for pci in pending_colors {
                let img = self.add_pre_emit(naga::Expression::GlobalVariable(pci.global));
                let loaded = self.emit_expr(
                    out,
                    naga::Expression::ImageLoad {
                        image: img,
                        coordinate: coord_zero,
                        array_index: None,
                        sample: None,
                        level: Some(zero_i32),
                    },
                );
                let mut val = match self.air.get_type(pci.param_ty)? {
                    AirType::Vector { len: 4, .. } => loaded,
                    AirType::Vector { len: 3, .. } => self.emit_expr(
                        out,
                        naga::Expression::Swizzle {
                            size: naga::VectorSize::Tri,
                            vector: loaded,
                            pattern: [
                                naga::SwizzleComponent::X,
                                naga::SwizzleComponent::Y,
                                naga::SwizzleComponent::Z,
                                naga::SwizzleComponent::W,
                            ],
                        },
                    ),
                    AirType::Vector { len: 2, .. } => self.emit_expr(
                        out,
                        naga::Expression::Swizzle {
                            size: naga::VectorSize::Bi,
                            vector: loaded,
                            pattern: [
                                naga::SwizzleComponent::X,
                                naga::SwizzleComponent::Y,
                                naga::SwizzleComponent::Z,
                                naga::SwizzleComponent::W,
                            ],
                        },
                    ),
                    _ => self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: loaded,
                            index: 0,
                        },
                    ),
                };
                if pci.is_signed {
                    val = self.bitcast_kind(val, naga::ScalarKind::Uint, out);
                }
                self.arg_values.insert(pci.arg_val_id, val);
                self.scope_stack[0].insert(pci.arg_val_id, val);
            }
        }
        let args_meta = self.entry_meta.args.clone();
        for (i, arg_kind) in args_meta.iter().enumerate() {
            let arg_val_id = self.func.arg_value_base + i;
            if self.bool_stage_in_args.contains(&arg_val_id) {
                if let Some(&raw_expr) = self.arg_values.get(&arg_val_id) {
                    let param_ty = self.func.param_tys[i];
                    let zero = self.splat_u32_like(param_ty, 0, out)?;
                    let b_expr = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::NotEqual,
                            left: raw_expr,
                            right: zero,
                        },
                    );
                    self.arg_values.insert(arg_val_id, b_expr);
                    self.scope_stack[0].insert(arg_val_id, b_expr);
                }
                continue;
            }
            if self.signed_stage_in_args.contains(&arg_val_id) {
                if let Some(&raw_expr) = self.arg_values.get(&arg_val_id) {
                    let u_expr = self.bitcast_kind(raw_expr, naga::ScalarKind::Uint, out);
                    self.arg_values.insert(arg_val_id, u_expr);
                    self.scope_stack[0].insert(arg_val_id, u_expr);
                }
                continue;
            }
            let ShaderArgKind::Builtin(builtin) = arg_kind else {
                continue;
            };
            let param_ty = self.func.param_tys[i];
            let Some(&raw_expr) = self.arg_values.get(&arg_val_id) else {
                continue;
            };

            let mut expr = raw_expr;
            let baseline = self.options.effective_matrix_tier() == SubgroupMatrixTier::Baseline;
            match builtin {
                AirBuiltin::LocalInvocationId if self.flatten_workgroup_1d => {
                    expr = self.reconstruct_local_id_from_index(raw_expr, out);
                }
                AirBuiltin::GlobalInvocationId if self.flatten_workgroup_1d => {
                    let local_id = self.reconstruct_local_id_from_index(raw_expr, out);
                    let group_id = self.ensure_naga_builtin_arg(AirBuiltin::WorkgroupId)?;
                    let wg = self.get_or_add_builtin(AirBuiltin::WorkgroupSize, param_ty)?;
                    let base = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Multiply,
                            left: group_id,
                            right: wg,
                        },
                    );
                    expr = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: base,
                            right: local_id,
                        },
                    );
                }
                AirBuiltin::GridSize => {
                    if self.options.grid_size.is_none() {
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
                }
                AirBuiltin::QuadgroupLocalInvocationId => {
                    let c3 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(3)));
                    expr = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: raw_expr,
                            right: c3,
                        },
                    );
                }
                AirBuiltin::QuadgroupId => {
                    let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
                    expr = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::ShiftRight,
                            left: raw_expr,
                            right: c2,
                        },
                    );
                }
                AirBuiltin::NumQuadgroups if self.options.local_size_spec_id_base != 0 => {
                    expr = self.emit_wg_group_count(raw_expr, 3, 2, out);
                }
                AirBuiltin::SubgroupLocalInvocationId if baseline => {
                    let c31 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(31)));
                    expr = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: raw_expr,
                            right: c31,
                        },
                    );
                }
                AirBuiltin::SubgroupId if baseline => {
                    let c5 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(5)));
                    expr = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::ShiftRight,
                            left: raw_expr,
                            right: c5,
                        },
                    );
                }
                AirBuiltin::NumSubgroups if baseline && self.options.local_size_spec_id_base != 0 => {
                    expr = self.emit_wg_group_count(raw_expr, 31, 5, out);
                }
                _ => {}
            }

            let base_is_vec3 = matches!(
                builtin,
                AirBuiltin::GlobalInvocationId
                    | AirBuiltin::LocalInvocationId
                    | AirBuiltin::WorkgroupId
                    | AirBuiltin::WorkgroupSize
                    | AirBuiltin::NumWorkgroups
                    | AirBuiltin::GridSize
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
                                    offset: if ppv.word_aligned {
                                        ByteOffset::WordDynamic(off)
                                    } else {
                                        ByteOffset::Dynamic(off)
                                    },
                                },
                            );
                        }
                    }
                } else if let Some(&lv) = self.spill_vars.get(result) {
                    let loaded = if !self.in_state_machine
                        && self.active_pred.is_none()
                        && !self.loop_header_blocks.contains(&self.cur_block)
                    {
                        if let Some(&lit) = self.const_spill_vals.get(&lv) {
                            self.add_pre_emit(naga::Expression::Literal(lit))
                        } else {
                            let ptr = self.add_pre_emit(naga::Expression::LocalVariable(lv));
                            self.emit_expr(out, naga::Expression::Load { pointer: ptr })
                        }
                    } else {
                        let ptr = self.add_pre_emit(naga::Expression::LocalVariable(lv));
                        self.emit_expr(out, naga::Expression::Load { pointer: ptr })
                    };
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
                    let loaded_offset = if self.ptr_align4.contains(result) {
                        let w = self.offset_to_word_u32_expr(ByteOffset::Dynamic(off), out);
                        ByteOffset::WordDynamic(w)
                    } else {
                        ByteOffset::Dynamic(off)
                    };
                    self.bind_ptr(
                        *result,
                        PtrInfo {
                            base: loaded_base,
                            offset: loaded_offset,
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
                    let both_w = self.ptr_align4.contains(result)
                        || ((matches!(pt.offset, ByteOffset::Const(v) if (v & 3) == 0)
                            || matches!(pt.offset, ByteOffset::WordDynamic(_)))
                            && (matches!(pf.offset, ByteOffset::Const(v) if (v & 3) == 0)
                                || matches!(pf.offset, ByteOffset::WordDynamic(_))));
                    let (ot, of) = if both_w {
                        (
                            self.offset_to_word_u32_expr(pt.offset, out),
                            self.offset_to_word_u32_expr(pf.offset, out),
                        )
                    } else {
                        (
                            self.offset_to_u32_expr(pt.offset, out),
                            self.offset_to_u32_expr(pf.offset, out),
                        )
                    };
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
                            offset: if both_w {
                                ByteOffset::WordDynamic(sel_off)
                            } else {
                                ByteOffset::Dynamic(sel_off)
                            },
                        },
                        out,
                    );
                } else {
                    let raw_c = self.eval_value(*cond, out)?;
                    let c = self.coerce_to_bool_like(raw_c, out);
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
                let vec_ty = self.air.resolve_value(self.func, *vec)?.ty;
                let v = self.eval_value(*vec, out)?;
                let elem = if self.is_simdgroup_mat_type(vec_ty) {
                    if let Some(ci) = self.const_u32(*index) {
                        if ci < 2 {
                            self.emit_expr(
                                out,
                                naga::Expression::AccessIndex { base: v, index: ci },
                            )
                        } else {
                            self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)))
                        }
                    } else {
                        let idx = self.eval_value(*index, out)?;
                        let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                        let clamped = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::And,
                                left: idx,
                                right: c1,
                            },
                        );
                        self.emit_expr(
                            out,
                            naga::Expression::Access {
                                base: v,
                                index: clamped,
                            },
                        )
                    }
                } else if let Some(ci) = self.const_u32(*index) {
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
                let eff_len = if self.is_simdgroup_mat_type(*ty) {
                    2
                } else {
                    *len
                };
                let nty = self.lower_value_type(*ty)?;
                let base_v = self.eval_value(*vec, out)?;
                let ins_e = self.eval_value(*elem, out)?;
                if let Some(ci) = self.const_u32(*index) {
                    if ci >= eff_len {
                        self.bind_val(*result, base_v, out);
                    } else {
                        let mut comps = Vec::with_capacity(eff_len as usize);
                        for i in 0..eff_len {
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
                    }
                } else {
                    let idx = self.eval_value(*index, out)?;
                    let mut comps = Vec::with_capacity(eff_len as usize);
                    for i in 0..eff_len {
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
                let mask_lanes = self.extract_const_int_vec(*mask, *out_len as usize)?;
                if mask_lanes.len() != *out_len as usize {
                    return Err(AirError::Lower(
                        "shufflevector mask length mismatch".to_string(),
                    ));
                }
                let out_is_sgm = self.is_simdgroup_mat_type(*ty);
                let v1_is_sgm = self.is_simdgroup_mat_type(v1_ty);
                if out_is_sgm || v1_is_sgm {
                    // Per-lane `vec2<f32>` simdgroup_matrix packing/unpacking (Apple MLX steel_gemm!).
                    let eff_out_len = if out_is_sgm { 2usize } else { *out_len as usize };
                    let v1_eff_len = if v1_is_sgm { 2u32 } else { *len1 };
                    let a = self.eval_value(*v1, out)?;
                    if eff_out_len == 2
                        && v1_eff_len == 2
                        && mask_lanes.len() >= 2
                        && mask_lanes[0] == Some(0)
                        && mask_lanes[1] == Some(1)
                    {
                        self.bind_val(*result, a, out);
                    } else {
                        let b = self.eval_value(*v2, out)?;
                        let nty = self.lower_value_type(*ty)?;
                        let elem_nty = self.lower_value_type(*out_elem)?;
                        let two_len1 = len1.checked_mul(2).ok_or_else(|| {
                            AirError::Lower("shufflevector length overflow".to_string())
                        })?;
                        let mut comps = Vec::with_capacity(eff_out_len);
                        for &m in mask_lanes.iter().take(eff_out_len) {
                            if let Some(idx) = m {
                                if idx < v1_eff_len {
                                    comps.push(self.emit_expr(
                                        out,
                                        naga::Expression::AccessIndex {
                                            base: a,
                                            index: idx,
                                        },
                                    ));
                                } else if idx >= *len1 && idx < two_len1 && (idx - *len1) < v1_eff_len {
                                    comps.push(self.emit_expr(
                                        out,
                                        naga::Expression::AccessIndex {
                                            base: b,
                                            index: idx - *len1,
                                        },
                                    ));
                                } else {
                                    comps.push(
                                        self.add_pre_emit(naga::Expression::ZeroValue(elem_nty)),
                                    );
                                }
                            } else {
                                comps.push(
                                    self.add_pre_emit(naga::Expression::ZeroValue(elem_nty)),
                                );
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
                } else {
                    let a = self.eval_value(*v1, out)?;
                    let b = self.eval_value(*v2, out)?;
                    let two_len1 = len1.checked_mul(2).ok_or_else(|| {
                        AirError::Lower("shufflevector length overflow".to_string())
                    })?;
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
                                comps.push(
                                    self.add_pre_emit(naga::Expression::ZeroValue(elem_nty)),
                                );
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
            }
            AirInst::ExtractValue {
                result,
                agg,
                indices,
                ..
            } => {
                if self.try_extract_ray_intersect_field(*result, *agg, indices, out)? {
                    return Ok(());
                }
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
        let (lhs, rhs) = if is_bool {
            (
                self.coerce_to_bool_like(lhs, out),
                self.coerce_to_bool_like(rhs, out),
            )
        } else {
            (lhs, rhs)
        };

        let res = match op {
            BinOp::Add | BinOp::Sub if is_bool => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::NotEqual,
                    left: lhs,
                    right: rhs,
                },
            ),
            BinOp::Mul if is_bool => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: lhs,
                    right: rhs,
                },
            ),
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

        let make_u32_like = |ctx: &mut Self, v: u32, out: &mut naga::Block| -> Result<naga::Handle<naga::Expression>, AirError> {
            let scalar = ctx.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(v)));
            if let AirType::Vector { len, .. } = ctx.air.get_type(op_ty)? {
                let vs = to_vec_size(*len)?;
                Ok(ctx.emit_expr(out, naga::Expression::Splat { size: vs, value: scalar }))
            } else {
                Ok(scalar)
            }
        };
        // Bitwise IEEE-754 NaN test: `(bitcast<u32>(x) & 0x7FFF_FFFFu) > 0x7F80_0000u`.
        // Metal MSL compiles WebGPU shaders with fast-math by default, which optimizes
        // `x != x` to `false` and `x == x` to `true`; bitwise NaN checks remain exact.
        let emit_is_nan = |ctx: &mut Self,
                               x: naga::Handle<naga::Expression>,
                               ordered: bool,
                               out: &mut naga::Block|
         -> Result<naga::Handle<naga::Expression>, AirError> {
            let bits = ctx.bitcast_kind(x, naga::ScalarKind::Uint, out);
            let abs_mask = make_u32_like(ctx, F32_ABS_MASK, out)?;
            let exp_mask = make_u32_like(ctx, F32_EXP_MASK, out)?;
            let abs_bits = ctx.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: bits,
                    right: abs_mask,
                },
            );
            let cmp_op = if ordered {
                naga::BinaryOperator::LessEqual
            } else {
                naga::BinaryOperator::Greater
            };
            Ok(ctx.emit_expr(
                out,
                naga::Expression::Binary {
                    op: cmp_op,
                    left: abs_bits,
                    right: exp_mask,
                },
            ))
        };

        match pred {
            CmpPred::FFalse => return make_const_bool(self, false),
            CmpPred::FTrue => return make_const_bool(self, true),
            CmpPred::FOrd => {
                let a = emit_is_nan(self, l, true, out)?;
                if l == r {
                    return Ok(a);
                }
                let b = emit_is_nan(self, r, true, out)?;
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
                let a = emit_is_nan(self, l, false, out)?;
                if l == r {
                    return Ok(a);
                }
                let b = emit_is_nan(self, r, false, out)?;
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
                let ne = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::NotEqual,
                        left: l,
                        right: r,
                    },
                );
                let ord_l = emit_is_nan(self, l, true, out)?;
                let ord_r = emit_is_nan(self, r, true, out)?;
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
                let nan_l = emit_is_nan(self, l, false, out)?;
                let any_nan = if l == r {
                    nan_l
                } else {
                    let nan_r = emit_is_nan(self, r, false, out)?;
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: nan_l,
                            right: nan_r,
                        },
                    )
                };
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
                let val = if matches!(self.air.get_type(dst_ty)?, AirType::Int(1)) {
                    let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                    let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                    let bit = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: off,
                            right: one,
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::NotEqual,
                            left: bit,
                            right: zero,
                        },
                    )
                } else {
                    off
                };
                self.bind_val(result, val, out);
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
                    let cond = self.coerce_to_bool_like(src, out);
                    let one = self.splat_u32_like(dst_ty, 1, out)?;
                    let zero = self.splat_u32_like(dst_ty, 0, out)?;
                    self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: cond,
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
                    let cond = self.coerce_to_bool_like(src, out);
                    let all_ones = self.splat_u32_like(dst_ty, u32::MAX, out)?;
                    let zero = self.splat_u32_like(dst_ty, 0, out)?;
                    let ext = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: cond,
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
                    let cond = self.coerce_to_bool_like(src, out);
                    let one = self.splat_u32_like(src_ty, 1, out)?;
                    let zero = self.splat_u32_like(src_ty, 0, out)?;
                    self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: cond,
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
                        target: naga::Scalar::F32,
                    },
                )
            }
            CastOp::SiToFp => {
                let s = if self.int_elem_bits(src_ty) == Some(1) {
                    let cond = self.coerce_to_bool_like(src, out);
                    let all_ones = self.splat_u32_like(src_ty, u32::MAX, out)?;
                    let zero = self.splat_u32_like(src_ty, 0, out)?;
                    let u = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: cond,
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
                        target: naga::Scalar::F32,
                    },
                )
            }
            CastOp::FpToUi => {
                let u = self.emit_expr(
                    out,
                    naga::Expression::As {
                        expr: src,
                        target: naga::Scalar::U32,
                    },
                );
                if self.int_elem_bits(dst_ty) == Some(1) {
                    let one = self.splat_u32_like(dst_ty, 1, out)?;
                    let zero = self.splat_u32_like(dst_ty, 0, out)?;
                    let bit = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: u,
                            right: one,
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::NotEqual,
                            left: bit,
                            right: zero,
                        },
                    )
                } else {
                    self.mask_narrow_uint(u, dst_ty, out)?
                }
            }
            CastOp::FpToSi => {
                let s = self.emit_expr(
                    out,
                    naga::Expression::As {
                        expr: src,
                        target: naga::Scalar::I32,
                    },
                );
                let u = self.bitcast_kind(s, naga::ScalarKind::Uint, out);
                if self.int_elem_bits(dst_ty) == Some(1) {
                    let one = self.splat_u32_like(dst_ty, 1, out)?;
                    let zero = self.splat_u32_like(dst_ty, 0, out)?;
                    let bit = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: u,
                            right: one,
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::NotEqual,
                            left: bit,
                            right: zero,
                        },
                    )
                } else {
                    self.mask_narrow_uint(u, dst_ty, out)?
                }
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
                let mask =
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(U16_MASK)));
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
            (AirType::Int(16), AirType::BFloat) => Ok(self.bf16_u16_to_f32_expr(src, out)),
            (AirType::BFloat, AirType::Int(16)) => Ok(self.f32_to_bf16_u16_expr(src, out)),
            (AirType::Int(32), AirType::Vector { elem, len: 2 })
                if matches!(self.air.get_type(*elem)?, AirType::BFloat) =>
            {
                let c16 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(16)));
                let lo_u16 = self.mask_u32_bits(src, 16, out);
                let hi_u16 = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: src,
                        right: c16,
                    },
                );
                let lo = self.bf16_u16_to_f32_expr(lo_u16, out);
                let hi = self.bf16_u16_to_f32_expr(hi_u16, out);
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: self.ty_vec2_f32,
                        components: vec![lo, hi],
                    },
                ))
            }
            (AirType::Vector { elem, len: 2 }, AirType::Int(32))
                if matches!(self.air.get_type(*elem)?, AirType::BFloat) =>
            {
                let c16 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(16)));
                let x = self.emit_expr(out, naga::Expression::AccessIndex { base: src, index: 0 });
                let y = self.emit_expr(out, naga::Expression::AccessIndex { base: src, index: 1 });
                let lo = self.f32_to_bf16_u16_expr(x, out);
                let hi = self.f32_to_bf16_u16_expr(y, out);
                let hi_sh = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: hi,
                        right: c16,
                    },
                );
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: lo,
                        right: hi_sh,
                    },
                ))
            }
            (AirType::Int(64), AirType::Vector { elem, len: 2 }) => {
                let d_nty = self.lower_value_type(dst_ty)?;
                match self.air.get_type(*elem)? {
                    AirType::Int(32) => {
                        let z = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                        Ok(self.emit_expr(
                            out,
                            naga::Expression::Compose {
                                ty: d_nty,
                                components: vec![src, z],
                            },
                        ))
                    }
                    AirType::Float => {
                        let lo = self.bitcast_kind(src, naga::ScalarKind::Float, out);
                        let z =
                            self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)));
                        Ok(self.emit_expr(
                            out,
                            naga::Expression::Compose {
                                ty: d_nty,
                                components: vec![lo, z],
                            },
                        ))
                    }
                    _ => Err(AirError::Lower(format!(
                        "unsupported bitcast from {st:?} to {dt:?}"
                    ))),
                }
            }
            (AirType::Vector { elem, len: 2 }, AirType::Int(64)) => {
                let lo = self.emit_expr(out, naga::Expression::AccessIndex { base: src, index: 0 });
                match self.air.get_type(*elem)? {
                    AirType::Int(32) => Ok(lo),
                    AirType::Float => Ok(self.bitcast_kind(lo, naga::ScalarKind::Uint, out)),
                    _ => Err(AirError::Lower(format!(
                        "unsupported bitcast from {st:?} to {dt:?}"
                    ))),
                }
            }
            (AirType::Int(32), AirType::Vector { elem, len: 4 })
                if matches!(self.air.get_type(*elem)?, AirType::Int(8)) =>
            {
                let d_nty = self.lower_value_type(dst_ty)?;
                let mut comps = Vec::with_capacity(4);
                for sh in [0u32, 8, 16, 24] {
                    let s = if sh == 0 {
                        src
                    } else {
                        let sh_lit =
                            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(sh)));
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::ShiftRight,
                                left: src,
                                right: sh_lit,
                            },
                        )
                    };
                    comps.push(self.mask_u32_bits(s, 8, out));
                }
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: d_nty,
                        components: comps,
                    },
                ))
            }
            (AirType::Vector { elem, len: 4 }, AirType::Int(32))
                if matches!(self.air.get_type(*elem)?, AirType::Int(8)) =>
            {
                let mut acc = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                for i in 0..4u32 {
                    let lane =
                        self.emit_expr(out, naga::Expression::AccessIndex { base: src, index: i });
                    let b = self.mask_u32_bits(lane, 8, out);
                    let shifted = if i == 0 {
                        b
                    } else {
                        let sh =
                            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(i * 8)));
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::ShiftLeft,
                                left: b,
                                right: sh,
                            },
                        )
                    };
                    acc = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: acc,
                            right: shifted,
                        },
                    );
                }
                Ok(acc)
            }
            (AirType::Vector { elem: se, len: sl }, AirType::Vector { elem: de, len: dl })
                if sl == dl =>
            {
                let st_e = self.air.get_type(*se)?.clone();
                let dt_e = self.air.get_type(*de)?.clone();
                match (&st_e, &dt_e) {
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
                        } else if *sl <= 4 {
                            let mut comps = Vec::with_capacity(*sl as usize);
                            for i in 0..*sl {
                                let lane = self.emit_expr(
                                    out,
                                    naga::Expression::AccessIndex {
                                        base: src,
                                        index: i,
                                    },
                                );
                                comps.push(self.emit_value_bitcast(lane, *se, *de, out)?);
                            }
                            Ok(self.emit_expr(
                                out,
                                naga::Expression::Compose {
                                    ty: d_nty,
                                    components: comps,
                                },
                            ))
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
        if self.try_emit_graphics_call(&name, result, ret_ty, args, out)? {
            return Ok(());
        }
        if self.try_emit_raytracing_call(&name, result, ret_ty, args, out)? {
            return Ok(());
        }
        if name.starts_with("llvm.expect.") {
            if let (Some(r), Some(&a0)) = (result, args.first()) {
                let v = self.eval_value(a0, out)?;
                self.bind_val(r, v, out);
            }
            return Ok(());
        }
        // Apple AIR uniformity hint (`air.is_uniform.*`): lower cleanly to constant `true`.
        if name == "air.is_uniform" || name.starts_with("air.is_uniform.") {
            if let Some(r) = result {
                let val = if matches!(self.air.get_type(ret_ty)?, AirType::Int(1)) {
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(true)))
                } else {
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)))
                };
                self.bind_val(r, val, out);
            }
            return Ok(());
        }
        // Apple AIR runtime simdgroup size query (`air.get_simdgroup_size.*`).
        if name == "air.get_simdgroup_size" || name.starts_with("air.get_simdgroup_size.") {
            if let Some(r) = result {
                let raw = self.get_or_add_builtin(AirBuiltin::SubgroupSize, ret_ty)?;
                let masked = self.mask_narrow_uint(raw, ret_ty, out)?;
                self.bind_val(r, masked, out);
            }
            return Ok(());
        }
        // Apple AIR function-constant predicate normalizer (`air.normalize_function_constant_predicate.*`).
        if name.starts_with("air.normalize_function_constant_predicate") {
            if let (Some(r), Some(&a0)) = (result, args.first()) {
                let nz = self.eval_bool(a0, out)?;
                let norm = if matches!(self.air.get_type(ret_ty)?, AirType::Int(1)) {
                    nz
                } else {
                    let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                    let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                    self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: nz,
                            accept: one,
                            reject: zero,
                        },
                    )
                };
                self.bind_val(r, norm, out);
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
            let has_workgroup_mem = self.has_simdgroup_matrix
                || self
                    .module
                    .global_variables
                    .iter()
                    .any(|(_, gv)| gv.space == naga::AddressSpace::WorkGroup);
            let barrier = match args.first().and_then(|&a| self.const_u32(a)) {
                Some(flags) => {
                    let mut b = naga::Barrier::empty();
                    if (flags & 1) != 0 {
                        b |= naga::Barrier::STORAGE;
                    }
                    if has_workgroup_mem && (flags == 0 || (flags & 2) != 0) {
                        b |= naga::Barrier::WORK_GROUP;
                    }
                    b
                }
                None => {
                    if has_workgroup_mem {
                        naga::Barrier::WORK_GROUP | naga::Barrier::STORAGE
                    } else {
                        naga::Barrier::STORAGE
                    }
                }
            };
            if barrier.is_empty() {
                return Ok(());
            }
            out.push(
                naga::Statement::ControlBarrier(barrier),
                naga::Span::UNDEFINED,
            );
            return Ok(());
        }
        if name.starts_with("air.simdgroup.barrier") {
            // Standard W3C WebGPU WGSL does not include `subgroupBarrier()`.
            // When `mem_flags == 0` (`mem_none`, used by MLX steel_gemm as a compiler scheduling
            // hint), this is a no-op; when memory flags are non-zero, emit a portable
            // `workgroupBarrier()` (plus `storageBarrier()` if device memory flag is set).
            let flags = args.first().and_then(|&a| self.const_u32(a)).unwrap_or(0);
            if flags == 0 {
                return Ok(());
            }
            if self.in_state_machine {
                return Err(AirError::Lower(
                    "simdgroup barrier inside irreducible control flow is unsupported".to_string(),
                ));
            }
            let mut b = naga::Barrier::WORK_GROUP;
            if (flags & 1) != 0 {
                b |= naga::Barrier::STORAGE;
            }
            out.push(naga::Statement::ControlBarrier(b), naga::Span::UNDEFINED);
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
            let dst_aligned4 = matches!(dst.offset, ByteOffset::Const(c) if (c & 3) == 0)
                || matches!(dst.offset, ByteOffset::WordDynamic(_))
                || self.ptr_align4.contains(&args[0]);
            // Fast 32-bit word fill when 4-byte aligned (static or WordDynamic).
            if dst_aligned4 && len >= 4 {
                let dst_w = match dst.offset {
                    ByteOffset::Const(_) | ByteOffset::WordDynamic(_) => dst,
                    ByteOffset::Dynamic(_) => PtrInfo {
                        base: dst.base,
                        offset: ByteOffset::WordDynamic(
                            self.offset_to_word_u32_expr(dst.offset, out),
                        ),
                    },
                };
                let b = self.mask_u32_bits(byte_val, 8, out);
                let m = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                    BYTE_SPLAT_MUL,
                )));
                let word = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Multiply,
                        left: b,
                        right: m,
                    },
                );
                let words = len / 4;
                for wi in 0..words {
                    let dp = self.add_byte_offset(dst_w, ByteOffset::Const(wi * 4), out);
                    self.store_u32_word(dp.base, dp.offset, word, out)?;
                }
                for bi in (words * 4)..len {
                    let p = self.add_byte_offset(dst, ByteOffset::Const(bi), out);
                    self.store_u8(p, byte_val, out)?;
                }
                return Ok(());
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
            let src_aligned4 = matches!(src.offset, ByteOffset::Const(s) if (s & 3) == 0)
                || matches!(src.offset, ByteOffset::WordDynamic(_))
                || self.ptr_align4.contains(&args[1]);
            let dst_aligned4 = matches!(dst.offset, ByteOffset::Const(d) if (d & 3) == 0)
                || matches!(dst.offset, ByteOffset::WordDynamic(_))
                || self.ptr_align4.contains(&args[0]);
            let norm_word_ptr = |this: &mut Self, p: PtrInfo, out: &mut naga::Block| -> PtrInfo {
                match p.offset {
                    ByteOffset::Const(_) | ByteOffset::WordDynamic(_) => p,
                    ByteOffset::Dynamic(_) => PtrInfo {
                        base: p.base,
                        offset: ByteOffset::WordDynamic(this.offset_to_word_u32_expr(p.offset, out)),
                    },
                }
            };
            let both_aligned4 = src_aligned4 && dst_aligned4;
            if is_memmove {
                if both_aligned4 && (len & 3) == 0 {
                    let src_w = norm_word_ptr(self, src, out);
                    let dst_w = norm_word_ptr(self, dst, out);
                    let words = (len / 4) as usize;
                    let mut buf = Vec::with_capacity(words);
                    for wi in 0..words {
                        let sp = self.add_byte_offset(src_w, ByteOffset::Const((wi as u32) * 4), out);
                        buf.push(self.load_u32_word(sp.base, sp.offset, out)?);
                    }
                    for (wi, w) in buf.into_iter().enumerate() {
                        let dp = self.add_byte_offset(dst_w, ByteOffset::Const((wi as u32) * 4), out);
                        self.store_u32_word(dp.base, dp.offset, w, out)?;
                    }
                } else if dst_aligned4 && (len & 3) == 0 {
                    let dst_w = norm_word_ptr(self, dst, out);
                    let words = (len / 4) as usize;
                    let mut buf = Vec::with_capacity(words);
                    for wi in 0..words {
                        let sp = self.add_byte_offset(src, ByteOffset::Const((wi as u32) * 4), out);
                        buf.push(self.load_u32_packed_bytes(sp, out)?);
                    }
                    for (wi, w) in buf.into_iter().enumerate() {
                        let dp = self.add_byte_offset(dst_w, ByteOffset::Const((wi as u32) * 4), out);
                        self.store_u32_word(dp.base, dp.offset, w, out)?;
                    }
                } else {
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
                }
            } else if both_aligned4 && len >= 4 {
                let src_w = norm_word_ptr(self, src, out);
                let dst_w = norm_word_ptr(self, dst, out);
                let words = len / 4;
                for wi in 0..words {
                    let off = ByteOffset::Const(wi * 4);
                    let sp = self.add_byte_offset(src_w, off, out);
                    let dp = self.add_byte_offset(dst_w, off, out);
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
            } else if dst_aligned4 && len >= 4 {
                // Destination is 4-byte aligned while source may be unaligned: pack 4 bytes
                // from source into each 32-bit word so destination still emits plain word stores
                // (zero atomic RMW overhead on workgroup/storage tiles!).
                let dst_w = norm_word_ptr(self, dst, out);
                let words = len / 4;
                for wi in 0..words {
                    let off = ByteOffset::Const(wi * 4);
                    let sp = self.add_byte_offset(src, off, out);
                    let dp = self.add_byte_offset(dst_w, off, out);
                    let w = self.load_u32_packed_bytes(sp, out)?;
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
            let op_part = name.split('.').nth(3).unwrap_or("");
            let is_fp = matches!(
                self.air.get_type(ret_ty),
                Ok(AirType::Float | AirType::Half | AirType::BFloat)
            ) || args
                .get(1)
                .and_then(|&a| self.air.resolve_value(self.func, a).ok())
                .is_some_and(|v| {
                    matches!(
                        self.air.get_type(v.ty),
                        Ok(AirType::Float | AirType::Half | AirType::BFloat)
                    )
                });
            if op_part == "load" {
                let w = self.load_u32_word(pinfo.base, pinfo.offset, out)?;
                let v = if is_fp {
                    self.bitcast_kind(w, naga::ScalarKind::Float, out)
                } else {
                    w
                };
                if let Some(r) = result {
                    self.bind_val(r, v, out);
                }
                return Ok(());
            } else if op_part == "store" && args.len() >= 2 {
                let raw = self.eval_value(args[1], out)?;
                let v = if is_fp {
                    self.bitcast_kind(raw, naga::ScalarKind::Uint, out)
                } else {
                    raw
                };
                self.store_u32_word(pinfo.base, pinfo.offset, v, out)?;
                return Ok(());
            } else if op_part == "cmpxchg" && args.len() >= 3 {
                let exp_pinfo = self.eval_ptr(args[1], out)?;
                let desired_raw = self.eval_value(args[2], out)?;
                let desired = if is_fp {
                    self.bitcast_kind(desired_raw, naga::ScalarKind::Uint, out)
                } else {
                    desired_raw
                };
                let exchanged = self.emit_atomic_cmpxchg(pinfo, exp_pinfo, desired, out)?;
                if let Some(r) = result {
                    self.bind_val(r, exchanged, out);
                }
                return Ok(());
            } else if args.len() >= 2 {
                let is_signed = name.contains(".s.");
                let rmw_op = match op_part {
                    "add" => AtomicRmwOp::Add,
                    "sub" => AtomicRmwOp::Sub,
                    "and" => AtomicRmwOp::And,
                    "or" => AtomicRmwOp::Or,
                    "xor" => AtomicRmwOp::Xor,
                    "xchg" => AtomicRmwOp::Xchg,
                    "min" => {
                        if is_signed {
                            AtomicRmwOp::Min
                        } else {
                            AtomicRmwOp::UMin
                        }
                    }
                    "max" => {
                        if is_signed {
                            AtomicRmwOp::Max
                        } else {
                            AtomicRmwOp::UMax
                        }
                    }
                    _ => {
                        return Err(AirError::Lower(format!(
                            "unsupported atomic intrinsic '{name}'"
                        )));
                    }
                };
                let v = self.eval_value(args[1], out)?;
                let old = if is_fp {
                    self.emit_atomic_fp32_rmw(pinfo, rmw_op, v, out)?
                } else if matches!(rmw_op, AtomicRmwOp::Min | AtomicRmwOp::Max) {
                    self.emit_atomic_i32_minmax(pinfo, matches!(rmw_op, AtomicRmwOp::Max), v, out)?
                } else {
                    self.emit_atomic_rmw(pinfo, rmw_op, v, out)?
                };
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
                let dst_is_bool = self.int_elem_bits(ret_ty) == Some(1);
                let src_is_bool = self.int_elem_bits(src_ty) == Some(1);
                let v = if dst_is_bool {
                    if src_k == "f" {
                        let fz = self.splat_f32_like(src_ty, 0.0, out)?;
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::NotEqual,
                                left: src,
                                right: fz,
                            },
                        )
                    } else if src_is_bool {
                        self.coerce_to_bool_like(src, out)
                    } else {
                        let m = self.mask_narrow_uint(src, src_ty, out)?;
                        let uz = self.splat_u32_like(src_ty, 0, out)?;
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::NotEqual,
                                left: m,
                                right: uz,
                            },
                        )
                    }
                } else {
                    match (dst_k, src_k) {
                        ("f", "u") => {
                            let m = if src_is_bool {
                                let cond = self.coerce_to_bool_like(src, out);
                                let one = self.splat_u32_like(src_ty, 1, out)?;
                                let zero = self.splat_u32_like(src_ty, 0, out)?;
                                self.emit_expr(
                                    out,
                                    naga::Expression::Select {
                                        condition: cond,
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
                                    target: naga::Scalar::F32,
                                },
                            )
                        }
                        ("f", "s") => {
                            let s = if src_is_bool {
                                let cond = self.coerce_to_bool_like(src, out);
                                let all_ones = self.splat_u32_like(src_ty, u32::MAX, out)?;
                                let zero = self.splat_u32_like(src_ty, 0, out)?;
                                let u = self.emit_expr(
                                    out,
                                    naga::Expression::Select {
                                        condition: cond,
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
                                    target: naga::Scalar::F32,
                                },
                            )
                        }
                        ("f", "f") => src,
                        ("u", "f") => {
                            let u = self.emit_expr(
                                out,
                                naga::Expression::As {
                                    expr: src,
                                    target: naga::Scalar::U32,
                                },
                            );
                            self.mask_narrow_uint(u, ret_ty, out)?
                        }
                        ("s", "f") => {
                            let s = self.emit_expr(
                                out,
                                naga::Expression::As {
                                    expr: src,
                                    target: naga::Scalar::I32,
                                },
                            );
                            let u = self.bitcast_kind(s, naga::ScalarKind::Uint, out);
                            self.mask_narrow_uint(u, ret_ty, out)?
                        }
                        ("s", "s") | ("u", "s") => {
                            let u = if src_is_bool {
                                let cond = self.coerce_to_bool_like(src, out);
                                let all_ones = self.splat_u32_like(ret_ty, u32::MAX, out)?;
                                let zero = self.splat_u32_like(ret_ty, 0, out)?;
                                self.emit_expr(
                                    out,
                                    naga::Expression::Select {
                                        condition: cond,
                                        accept: all_ones,
                                        reject: zero,
                                    },
                                )
                            } else {
                                let s = self.as_signed(src, src_ty, out)?;
                                self.bitcast_kind(s, naga::ScalarKind::Uint, out)
                            };
                            self.mask_narrow_uint(u, ret_ty, out)?
                        }
                        _ => {
                            let m = if src_is_bool {
                                let cond = self.coerce_to_bool_like(src, out);
                                let one = self.splat_u32_like(ret_ty, 1, out)?;
                                let zero = self.splat_u32_like(ret_ty, 0, out)?;
                                self.emit_expr(
                                    out,
                                    naga::Expression::Select {
                                        condition: cond,
                                        accept: one,
                                        reject: zero,
                                    },
                                )
                            } else {
                                self.mask_narrow_uint(src, src_ty, out)?
                            };
                            self.mask_narrow_uint(m, ret_ty, out)?
                        }
                    }
                };
                if let Some(r) = result {
                    self.bind_val(r, v, out);
                }
                return Ok(());
            }
        }

        // Apple AIR 8x8 simdgroup matrix intrinsics (`air.simdgroup_matrix_8x8_*`).
        if name.starts_with("air.simdgroup_matrix_8x8_") {
            if self.in_state_machine {
                return Err(AirError::Lower(
                    "simdgroup_matrix operation inside irreducible control flow is unsupported"
                        .to_string(),
                ));
            }
            return self.emit_simdgroup_matrix_call(&name, result, ret_ty, args, out);
        }

        // Apple AIR quadgroup collective & shuffle intrinsics (`air.quad_*`).
        if name.starts_with("air.quad_") && !args.is_empty() {
            if self.in_state_machine {
                return Err(AirError::Lower(
                    "quadgroup operation inside irreducible control flow is unsupported"
                        .to_string(),
                ));
            }
            if let Some(val) = self.try_emit_quad_intrinsic(&name, ret_ty, args, out)? {
                if let Some(r) = result {
                    self.bind_val(r, val, out);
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
            let m_mag = self.splat_u32_like(ret_ty, F32_ABS_MASK, out)?;
            let m_sgn = self.splat_u32_like(ret_ty, F32_SIGN_MASK, out)?;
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

        // `air.fmod(x, y)` -> `x - trunc(x / y) * y`
        if base == "fmod" && args.len() >= 2 {
            let x = self.eval_value(args[0], out)?;
            let y = self.eval_value(args[1], out)?;
            let q = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Divide,
                    left: x,
                    right: y,
                },
            );
            let t = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Trunc,
                    arg: q,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let prod = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: t,
                    right: y,
                },
            );
            return Ok(Some(self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Subtract,
                    left: x,
                    right: prod,
                },
            )));
        }

        // `air.ldexp(x, exp)` -> WGSL `ldexp(x, i32(exp))`
        if base == "ldexp" && args.len() >= 2 {
            let x = self.eval_value(args[0], out)?;
            let e_raw = self.eval_value(args[1], out)?;
            let e_ty = self.air.resolve_value(self.func, args[1])?.ty;
            let e_signed = self.as_signed(e_raw, e_ty, out)?;
            return Ok(Some(self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Ldexp,
                    arg: x,
                    arg1: Some(e_signed),
                    arg2: None,
                    arg3: None,
                },
            )));
        }

        // `air.log10(x)` -> `log2(x) * log10(2)`
        if base == "log10" && !args.is_empty() {
            let x = self.eval_value(args[0], out)?;
            let l2 = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Log2,
                    arg: x,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let scale = self.splat_f32_like(ret_ty, std::f32::consts::LOG10_2, out)?;
            return Ok(Some(self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: l2,
                    right: scale,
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
        if base == "pow"
            && matches!(
                self.air.get_type(ret_ty),
                Ok(AirType::Float | AirType::Half | AirType::BFloat)
            )
        {
            // WGSL pow(x, y) is undefined / NaN for x < 0 (implemented as exp2(y * log2(x))),
            // whereas Metal pow(x, y) supports negative bases with integer exponents and 0^0 = 1.
            let x = a0;
            let y = a1.unwrap();
            let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)));
            let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(1.0)));
            let half = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.5)));
            let two = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(2.0)));
            let abs_x = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Abs,
                    arg: x,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let raw_pow = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Pow,
                    arg: abs_x,
                    arg1: Some(y),
                    arg2: None,
                    arg3: None,
                },
            );
            let y_is_zero = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Equal,
                    left: y,
                    right: zero,
                },
            );
            let x_is_zero = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Equal,
                    left: abs_x,
                    right: zero,
                },
            );
            let y_gt_zero = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Greater,
                    left: y,
                    right: zero,
                },
            );
            let zero_pos = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: x_is_zero,
                    right: y_gt_zero,
                },
            );
            let mag0 = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: zero_pos,
                    accept: zero,
                    reject: raw_pow,
                },
            );
            let mag = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: y_is_zero,
                    accept: one,
                    reject: mag0,
                },
            );
            let is_neg_x = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Less,
                    left: x,
                    right: zero,
                },
            );
            let trunc_y = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Trunc,
                    arg: y,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let is_int_y = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Equal,
                    left: y,
                    right: trunc_y,
                },
            );
            let y_half = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: y,
                    right: half,
                },
            );
            let floor_half = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Floor,
                    arg: y_half,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let even_y = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: floor_half,
                    right: two,
                },
            );
            let is_odd_y = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::NotEqual,
                    left: even_y,
                    right: y,
                },
            );
            let neg_odd = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: is_neg_x,
                    right: is_odd_y,
                },
            );
            let neg_mag = self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::Negate,
                    expr: mag,
                },
            );
            let signed = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: neg_odd,
                    accept: neg_mag,
                    reject: mag,
                },
            );
            let not_int_y = self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::LogicalNot,
                    expr: is_int_y,
                },
            );
            let neg_frac = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: is_neg_x,
                    right: not_int_y,
                },
            );
            let nan_val = self.emit_f32_lit(f32::NAN, out);
            let res = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: neg_frac,
                    accept: nan_val,
                    reject: signed,
                },
            );
            return Ok(Some(res));
        }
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

    fn is_simdgroup_mat_type(&self, ty_id: TypeId) -> bool {
        self.has_simdgroup_matrix
            && matches!(
                self.air.get_type(ty_id),
                Ok(AirType::Vector { elem, len: 64 })
                    if matches!(
                        self.air.get_type(*elem),
                        Ok(AirType::Float | AirType::Half | AirType::BFloat)
                    )
            )
    }

    fn simdgroup_mat_elem_type(&self, ty_id: TypeId) -> Result<(TypeId, u32), AirError> {
        let AirType::Vector { elem, len: 64 } = self.air.get_type(ty_id)? else {
            return Err(AirError::Lower(
                "expected 64-element simdgroup_matrix vector type".to_string(),
            ));
        };
        let elem_bytes = match self.air.get_type(*elem)? {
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

    /// Compute `(sg_base, lane32, row, col0)` for Apple Silicon's exact 32-lane 8x8 Morton layout.
    ///
    /// On 64-lane AMD wavefronts `sg_base = sg_id & ~31u` isolates each 32-lane simdgroup
    /// independently when shuffling, while `lane32 = sg_id & 31u` indexes within 0..31.
    #[allow(clippy::type_complexity)]
    fn emit_sg32_morton_coords(
        &mut self,
        use_subgroup_builtin: bool,
        out: &mut naga::Block,
    ) -> Result<
        (
            naga::Handle<naga::Expression>,
            naga::Handle<naga::Expression>,
            naga::Handle<naga::Expression>,
            naga::Handle<naga::Expression>,
        ),
        AirError,
    > {
        let raw_id = if use_subgroup_builtin {
            self.ensure_naga_builtin_arg(AirBuiltin::SubgroupLocalInvocationId)?
        } else {
            self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?
        };
        let c31 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(SG32_LANE_MASK)));
        let c_mask_base =
            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(SG32_BASE_MASK)));
        let sg_base = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: raw_id,
                right: c_mask_base,
            },
        );
        let lane = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: raw_id,
                right: c31,
            },
        );
        // Apple Silicon Morton quad layout (matches MLX steel_gemm `get_coord(simd_lane_id)`):
        //   row  = ((lane & 16u) >> 2u) | ((lane & 6u) >> 1u)
        //   col0 = ((lane & 8u) >> 1u) | ((lane & 1u) << 1u)
        let c16 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(16)));
        let c8 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(8)));
        let c6 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(6)));
        let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
        let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));

        let r_hi = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: lane,
                right: c16,
            },
        );
        let r_hi_s = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: r_hi,
                right: c2,
            },
        );
        let r_lo = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: lane,
                right: c6,
            },
        );
        let r_lo_s = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: r_lo,
                right: c1,
            },
        );
        let row = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::InclusiveOr,
                left: r_hi_s,
                right: r_lo_s,
            },
        );

        let c_hi = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: lane,
                right: c8,
            },
        );
        let c_hi_s = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: c_hi,
                right: c1,
            },
        );
        let c_lo = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: lane,
                right: c1,
            },
        );
        let c_lo_s = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftLeft,
                left: c_lo,
                right: c1,
            },
        );
        let col0 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::InclusiveOr,
                left: c_hi_s,
                right: c_lo_s,
            },
        );

        Ok((sg_base, lane, row, col0))
    }

    fn workgroup_max_simdgroups(&self) -> u32 {
        let wg_total = self.options.workgroup_size[0]
            .saturating_mul(self.options.workgroup_size[1])
            .saturating_mul(self.options.workgroup_size[2]);
        wg_total.div_ceil(32).max(1)
    }

    /// Lazily allocate the reusable `vec2<f32>` accumulator local used to force step-by-step
    /// live-range termination of shuffled/loaded operands inside unrolled 8x8 MMA loops.
    fn get_or_create_mma_acc_var(&mut self) -> naga::Handle<naga::LocalVariable> {
        if let Some(lv) = self.mma_acc_var {
            return lv;
        }
        let lv = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_air2_mma_acc".to_string()),
                ty: self.ty_vec2_f32,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        self.mma_acc_var = Some(lv);
        lv
    }

    /// Lazily allocate the ping-pong slot parity local (`0u` / `1u`) for 1-barrier MMA.
    fn get_or_create_mma_slot_var(&mut self) -> naga::Handle<naga::LocalVariable> {
        if let Some(lv) = self.mma_slot_var {
            return lv;
        }
        let lv = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_air2_mma_slot".to_string()),
                ty: self.ty_u32,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        self.mma_slot_var = Some(lv);
        lv
    }

    /// Returns true when the fast bank-conflict-free workgroup scratchpad (PingPong 1-barrier
    /// or DualTile 2-barrier) fits inside WebGPU's 16 KiB minimum workgroup storage budget
    /// and the workgroup size is statically fixed (not specialized via Vulkan `LocalSizeId`).
    fn can_use_fast_mma_scratchpad(&self) -> bool {
        if self.options.local_size_spec_id_base != 0 {
            return false;
        }
        if self.mma_scratch_var.is_some() {
            return true;
        }
        let max_sgs = self.workgroup_max_simdgroups();
        let Some(dual_bytes) = max_sgs.checked_mul(MMA_DUAL_VEC2S * MMA_VEC2_BYTES) else {
            return false;
        };
        self.total_workgroup_bytes.saturating_add(dual_bytes) <= WEBGPU_MIN_WG_MEM
    }

    /// Lazily allocate the compact bank-conflict-free `vec2<f32>` workgroup scratchpad for MMA.
    /// Layout hierarchy (all fitting within WebGPU's 16 KiB minimum workgroup storage limit):
    /// 1. `PingPong` (`144 vec2<f32>/sg` = 1,152 B/sg): 2 slots x (A stride-5 + B stride-4) ->
    ///    only **1** `workgroupBarrier()` per 8x8 MMA!
    /// 2. `DualTile` (`72 vec2<f32>/sg` = 576 B/sg): A stride-5 + B stride-4 -> 2 barriers/MMA.
    /// 3. `SingleTile` (`40 vec2<f32>/sg` = 320 B/sg): reused stride-5 tile -> 4 barriers/MMA.
    fn get_or_create_mma_scratch_var(
        &mut self,
    ) -> Result<(naga::Handle<naga::GlobalVariable>, MmaScratchMode), AirError> {
        if let Some(cached) = self.mma_scratch_var {
            return Ok(cached);
        }
        let max_sgs = self.workgroup_max_simdgroups();
        let pp_elems = max_sgs.checked_mul(MMA_PP_VEC2S);
        let pp_bytes = pp_elems.and_then(|e| e.checked_mul(MMA_VEC2_BYTES));
        let dual_elems = max_sgs
            .checked_mul(MMA_DUAL_VEC2S)
            .ok_or_else(|| AirError::Lower("MMA scratchpad size overflow".to_string()))?;
        let dual_bytes = dual_elems
            .checked_mul(MMA_VEC2_BYTES)
            .ok_or_else(|| AirError::Lower("MMA scratchpad byte size overflow".to_string()))?;
        let (elems, bytes, mode) = if let (Some(pe), Some(pb)) = (pp_elems, pp_bytes) {
            if self.total_workgroup_bytes.saturating_add(pb) <= WEBGPU_MIN_WG_MEM {
                (pe, pb, MmaScratchMode::PingPong)
            } else if self.total_workgroup_bytes.saturating_add(dual_bytes) <= WEBGPU_MIN_WG_MEM {
                (dual_elems, dual_bytes, MmaScratchMode::DualTile)
            } else {
                let single_elems = max_sgs
                    .checked_mul(MMA_SINGLE_VEC2S)
                    .ok_or_else(|| AirError::Lower("MMA scratchpad size overflow".to_string()))?;
                let single_bytes = single_elems.checked_mul(MMA_VEC2_BYTES).ok_or_else(|| {
                    AirError::Lower("MMA scratchpad byte size overflow".to_string())
                })?;
                (single_elems, single_bytes, MmaScratchMode::SingleTile)
            }
        } else if self.total_workgroup_bytes.saturating_add(dual_bytes) <= WEBGPU_MIN_WG_MEM {
            (dual_elems, dual_bytes, MmaScratchMode::DualTile)
        } else {
            let single_elems = max_sgs
                .checked_mul(MMA_SINGLE_VEC2S)
                .ok_or_else(|| AirError::Lower("MMA scratchpad size overflow".to_string()))?;
            let single_bytes = single_elems.checked_mul(MMA_VEC2_BYTES).ok_or_else(|| {
                AirError::Lower("MMA scratchpad byte size overflow".to_string())
            })?;
            (single_elems, single_bytes, MmaScratchMode::SingleTile)
        };
        self.total_workgroup_bytes = self
            .total_workgroup_bytes
            .checked_add(bytes)
            .ok_or_else(|| AirError::Lower("total workgroup size overflow".to_string()))?;
        if self.total_workgroup_bytes > MAX_WORKGROUP_BYTES {
            return Err(AirError::Lower(format!(
                "Baseline MMA scratchpad pushes total workgroup memory past {MAX_WORKGROUP_BYTES} bytes"
            )));
        }
        let arr_ty = add_type(
            &mut self.module,
            naga::TypeInner::Array {
                base: self.ty_vec2_f32,
                size: naga::ArraySize::Constant(NonZeroU32::new(elems).expect("non-zero")),
                stride: MMA_VEC2_BYTES,
            },
            None,
        );
        let gv = self.module.global_variables.append(
            naga::GlobalVariable {
                name: Some("_air2_mma_scratch".to_string()),
                space: naga::AddressSpace::WorkGroup,
                binding: None,
                ty: arr_ty,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            naga::Span::UNDEFINED,
        );
        self.mma_scratch_var = Some((gv, mode));
        Ok((gv, mode))
    }

    /// Lazily allocate the compact reused 3-tile 8x8 workgroup staging array
    /// (`max_simdgroups * 192` floats: separate A, B, and C/D tiles per simdgroup,
    /// 3.0 KB for 4 simdgroups) for Tier 0 (`chromium_experimental_subgroup_matrix`).
    fn get_or_create_sgm_stage_var(
        &mut self,
    ) -> Result<naga::Handle<naga::GlobalVariable>, AirError> {
        if let Some(gv) = self.sgm_stage_var {
            return Ok(gv);
        }
        let max_sgs = self.workgroup_max_simdgroups();
        let elems = max_sgs
            .checked_mul(SGM_STAGE_FLOATS)
            .ok_or_else(|| AirError::Lower("subgroup_matrix stage size overflow".to_string()))?;
        let bytes = elems
            .checked_mul(4)
            .ok_or_else(|| AirError::Lower("subgroup_matrix stage byte size overflow".to_string()))?;
        self.total_workgroup_bytes = self
            .total_workgroup_bytes
            .checked_add(bytes)
            .ok_or_else(|| AirError::Lower("total workgroup size overflow".to_string()))?;
        if self.total_workgroup_bytes > MAX_WORKGROUP_BYTES {
            return Err(AirError::Lower(format!(
                "SubgroupMatrix staging array pushes total workgroup memory past {MAX_WORKGROUP_BYTES} bytes"
            )));
        }
        let arr_ty = add_type(
            &mut self.module,
            naga::TypeInner::Array {
                base: self.ty_f32,
                size: naga::ArraySize::Constant(NonZeroU32::new(elems).expect("non-zero")),
                stride: 4,
            },
            None,
        );
        let gv = self.module.global_variables.append(
            naga::GlobalVariable {
                name: Some("_air2_sgm_stage".to_string()),
                space: naga::AddressSpace::WorkGroup,
                binding: None,
                ty: arr_ty,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            naga::Span::UNDEFINED,
        );
        self.sgm_stage_var = Some(gv);
        Ok(gv)
    }

    /// Compute element pointer for one `(row, col)` of an 8x8 Metal 3 or Metal 4 matrix load/store.
    #[allow(clippy::too_many_arguments)]
    fn emit_mat_mem_elem_ptr(
        &mut self,
        base_ptr: PtrInfo,
        elem_bytes: u32,
        is_metal4: bool,
        row: naga::Handle<naga::Expression>,
        col: naga::Handle<naga::Expression>,
        ox: Option<naga::Handle<naga::Expression>>,
        oy: Option<naga::Handle<naga::Expression>>,
        m3_stride: Option<naga::Handle<naga::Expression>>,
        m3_trans: Option<naga::Handle<naga::Expression>>,
        m4_col_stride: Option<naga::Handle<naga::Expression>>,
        m4_row_stride: Option<naga::Handle<naga::Expression>>,
        out: &mut naga::Block,
    ) -> PtrInfo {
        let elem_off = if is_metal4 {
            let r = match oy {
                Some(y) => self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: row,
                        right: y,
                    },
                ),
                None => row,
            };
            let c = match ox {
                Some(x) => self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: col,
                        right: x,
                    },
                ),
                None => col,
            };
            let ro = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: r,
                    right: m4_row_stride.expect("metal4 row stride"),
                },
            );
            let co = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: c,
                    right: m4_col_stride.expect("metal4 col stride"),
                },
            );
            self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: ro,
                    right: co,
                },
            )
        } else {
            let (mut eff_r, mut eff_c) = match m3_trans {
                Some(t) => {
                    let er = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: t,
                            accept: col,
                            reject: row,
                        },
                    );
                    let ec = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: t,
                            accept: row,
                            reject: col,
                        },
                    );
                    (er, ec)
                }
                None => (row, col),
            };
            if let Some(y) = oy {
                eff_r = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: eff_r,
                        right: y,
                    },
                );
            }
            if let Some(x) = ox {
                eff_c = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: eff_c,
                        right: x,
                    },
                );
            }
            let ro = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: eff_r,
                    right: m3_stride.expect("metal3 stride"),
                },
            );
            self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: ro,
                    right: eff_c,
                },
            )
        };
        let shift = if elem_bytes == 2 { 1u32 } else { 2u32 };
        let sh_lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(shift)));
        let byte_delta = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftLeft,
                left: elem_off,
                right: sh_lit,
            },
        );
        self.add_byte_offset(base_ptr, ByteOffset::Dynamic(byte_delta), out)
    }

    fn eval_vec2_u32_pair(
        &mut self,
        vec_val: ValueId,
        out: &mut naga::Block,
    ) -> Result<(naga::Handle<naga::Expression>, naga::Handle<naga::Expression>), AirError> {
        let v = self.eval_value(vec_val, out)?;
        let x = self.emit_expr(out, naga::Expression::AccessIndex { base: v, index: 0 });
        let y = self.emit_expr(out, naga::Expression::AccessIndex { base: v, index: 1 });
        Ok((x, y))
    }

    /// 3-tier adaptive lowering for Apple `air.simdgroup_matrix_8x8_*` intrinsics:
    /// - Tier 0 (`SubgroupMatrix`): hardware-native `chromium_experimental_subgroup_matrix`
    /// - Tier 1 (`Subgroups`): zero-shared-memory register-tiled `subgroupShuffle` + `fma`
    /// - Tier 2 (`Baseline`): universal WebGPU 1.0 fallback using a compact stride-9 workgroup scratchpad
    fn emit_simdgroup_matrix_call(
        &mut self,
        name: &str,
        result: Option<ValueId>,
        ret_ty: TypeId,
        args: &[ValueId],
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        let tier = self.options.effective_matrix_tier();
        // Match the lane-indexing source used by multiply: the fast workgroup scratchpad
        // indexes virtual 32-lane simdgroups via `local_invocation_index & 31u`, so load/store
        // must use the same source on GPUs whose hardware subgroup size differs from 32.
        let use_sg_builtin = match tier {
            SubgroupMatrixTier::SubgroupMatrix => true,
            SubgroupMatrixTier::Subgroups | SubgroupMatrixTier::Auto => {
                !self.can_use_fast_mma_scratchpad()
            }
            SubgroupMatrixTier::Baseline => false,
        };

        // 1. `create` / `fill` / `init_filled`: splat scalar into per-lane `vec2<f32>`.
        if name.starts_with("air.simdgroup_matrix_8x8_create")
            || name.starts_with("air.simdgroup_matrix_8x8_fill")
            || name.starts_with("air.simdgroup_matrix_8x8_init_filled")
        {
            if args.is_empty() {
                return Err(AirError::Lower(
                    "missing simdgroup_matrix create scalar argument".to_string(),
                ));
            }
            let _ = self.simdgroup_mat_elem_type(ret_ty)?;
            let s = self.eval_value(args[0], out)?;
            let v = self.emit_expr(
                out,
                naga::Expression::Compose {
                    ty: self.ty_vec2_f32,
                    components: vec![s, s],
                },
            );
            if let Some(r) = result {
                self.bind_val(r, v, out);
            }
            return Ok(());
        }

        // 2. `load`: cooperative 8x8 load into per-lane `vec2<f32>` in Apple Morton layout.
        if name.starts_with("air.simdgroup_matrix_8x8_load") {
            if args.len() < 2 {
                return Err(AirError::Lower(
                    "malformed air.simdgroup_matrix_8x8_load arguments".to_string(),
                ));
            }
            let (elem_ty, elem_bytes) = self.simdgroup_mat_elem_type(ret_ty)?;
            let base_ptr = self.eval_ptr(args[0], out)?;
            let a1_ty = self.air.resolve_value(self.func, args[1])?.ty;
            let is_metal4 = matches!(self.air.get_type(a1_ty)?, AirType::Vector { len: 2, .. });
            let (m3_stride, m3_trans, m4_cs, m4_rs, ox, oy) = if is_metal4 {
                if args.len() < 4 {
                    return Err(AirError::Lower(
                        "malformed Metal 4 air.simdgroup_matrix_8x8_load arguments".to_string(),
                    ));
                }
                let (cs, rs) = self.eval_vec2_u32_pair(args[2], out)?;
                let (ox, oy) = self.eval_vec2_u32_pair(args[3], out)?;
                (None, None, Some(cs), Some(rs), Some(ox), Some(oy))
            } else {
                let stride = self.eval_value(args[1], out)?;
                let (ox, oy, trans) = if args.len() == 3 {
                    let a2_ty = self.air.resolve_value(self.func, args[2])?.ty;
                    if matches!(self.air.get_type(a2_ty)?, AirType::Int(1)) {
                        (None, None, Some(self.eval_bool(args[2], out)?))
                    } else if matches!(self.air.get_type(a2_ty)?, AirType::Vector { len: 2, .. }) {
                        let (x, y) = self.eval_vec2_u32_pair(args[2], out)?;
                        (Some(x), Some(y), None)
                    } else {
                        (None, None, None)
                    }
                } else if args.len() >= 4 {
                    let (x, y) = self.eval_vec2_u32_pair(args[2], out)?;
                    let t = self.eval_bool(args[3], out)?;
                    (Some(x), Some(y), Some(t))
                } else {
                    (None, None, None)
                };
                (Some(stride), trans, None, None, ox, oy)
            };

            let (_, _, row, col0) = self.emit_sg32_morton_coords(use_sg_builtin, out)?;
            let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
            let col1 = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: col0,
                    right: c1,
                },
            );
            let p0 = self.emit_mat_mem_elem_ptr(
                base_ptr, elem_bytes, is_metal4, row, col0, ox, oy, m3_stride, m3_trans, m4_cs,
                m4_rs, out,
            );
            let v0 = self.emit_mem_load(p0, elem_ty, out, 0)?;
            let p1 = self.emit_mat_mem_elem_ptr(
                base_ptr, elem_bytes, is_metal4, row, col1, ox, oy, m3_stride, m3_trans, m4_cs,
                m4_rs, out,
            );
            let v1 = self.emit_mem_load(p1, elem_ty, out, 0)?;
            let vec = self.emit_expr(
                out,
                naga::Expression::Compose {
                    ty: self.ty_vec2_f32,
                    components: vec![v0, v1],
                },
            );
            if let Some(r) = result {
                self.bind_val(r, vec, out);
            }
            return Ok(());
        }

        // 3. `store`: cooperative 8x8 store from per-lane `vec2<f32>` in Apple Morton layout.
        if name.starts_with("air.simdgroup_matrix_8x8_store") {
            if args.len() < 3 {
                return Err(AirError::Lower(
                    "malformed air.simdgroup_matrix_8x8_store arguments".to_string(),
                ));
            }
            let mat_ty = self.air.resolve_value(self.func, args[0])?.ty;
            let (elem_ty, elem_bytes) = self.simdgroup_mat_elem_type(mat_ty)?;
            let mat = self.eval_value(args[0], out)?;
            let base_ptr = self.eval_ptr(args[1], out)?;
            let a2_ty = self.air.resolve_value(self.func, args[2])?.ty;
            let is_metal4 = matches!(self.air.get_type(a2_ty)?, AirType::Vector { len: 2, .. });
            let (m3_stride, m3_trans, m4_cs, m4_rs, ox, oy) = if is_metal4 {
                if args.len() < 5 {
                    return Err(AirError::Lower(
                        "malformed Metal 4 air.simdgroup_matrix_8x8_store arguments".to_string(),
                    ));
                }
                let (cs, rs) = self.eval_vec2_u32_pair(args[3], out)?;
                let (ox, oy) = self.eval_vec2_u32_pair(args[4], out)?;
                (None, None, Some(cs), Some(rs), Some(ox), Some(oy))
            } else {
                let stride = self.eval_value(args[2], out)?;
                let (ox, oy, trans) = if args.len() == 4 {
                    let a3_ty = self.air.resolve_value(self.func, args[3])?.ty;
                    if matches!(self.air.get_type(a3_ty)?, AirType::Int(1)) {
                        (None, None, Some(self.eval_bool(args[3], out)?))
                    } else if matches!(self.air.get_type(a3_ty)?, AirType::Vector { len: 2, .. }) {
                        let (x, y) = self.eval_vec2_u32_pair(args[3], out)?;
                        (Some(x), Some(y), None)
                    } else {
                        (None, None, None)
                    }
                } else if args.len() >= 5 {
                    let (x, y) = self.eval_vec2_u32_pair(args[3], out)?;
                    let t = self.eval_bool(args[4], out)?;
                    (Some(x), Some(y), Some(t))
                } else {
                    (None, None, None)
                };
                (Some(stride), trans, None, None, ox, oy)
            };

            let (_, _, row, col0) = self.emit_sg32_morton_coords(use_sg_builtin, out)?;
            let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
            let col1 = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: col0,
                    right: c1,
                },
            );
            let m0 = self.emit_expr(out, naga::Expression::AccessIndex { base: mat, index: 0 });
            let m1 = self.emit_expr(out, naga::Expression::AccessIndex { base: mat, index: 1 });
            let p0 = self.emit_mat_mem_elem_ptr(
                base_ptr, elem_bytes, is_metal4, row, col0, ox, oy, m3_stride, m3_trans, m4_cs,
                m4_rs, out,
            );
            self.emit_mem_store(p0, elem_ty, m0, out, 0)?;
            let p1 = self.emit_mat_mem_elem_ptr(
                base_ptr, elem_bytes, is_metal4, row, col1, ox, oy, m3_stride, m3_trans, m4_cs,
                m4_rs, out,
            );
            self.emit_mem_store(p1, elem_ty, m1, out, 0)?;
            return Ok(());
        }

        // 4. `multiply_accumulate` / `multiply`: 3-tier adaptive 8x8 MMA.
        if name.starts_with("air.simdgroup_matrix_8x8_multiply") {
            let is_mac = name.starts_with("air.simdgroup_matrix_8x8_multiply_accumulate");
            let needed = if is_mac { 3usize } else { 2usize };
            if args.len() < needed {
                return Err(AirError::Lower(
                    "missing air.simdgroup_matrix_8x8_multiply arguments".to_string(),
                ));
            }
            let _ = self.simdgroup_mat_elem_type(ret_ty)?;
            let a_mat = self.eval_value(args[0], out)?;
            let b_mat = self.eval_value(args[1], out)?;
            let c_mat = if is_mac {
                Some(self.eval_value(args[2], out)?)
            } else {
                None
            };

            let res = match tier {
                SubgroupMatrixTier::SubgroupMatrix => {
                    self.emit_mma_tier0_subgroup_matrix(a_mat, b_mat, c_mat, out)?
                }
                SubgroupMatrixTier::Subgroups | SubgroupMatrixTier::Auto => {
                    // Empirical Apple Silicon Chrome Dawn benchmarks show vectorized ping-pong /
                    // dual-tile workgroup scratchpad MMA is >2.5x faster than `subgroupShuffle`
                    // MMA (24-shuffle crossbar bottleneck). Prefer the fast workgroup scratchpad
                    // whenever it fits inside WebGPU's 16 KiB minimum budget, falling back to
                    // zero-shared-memory 12-vec2 `subgroupShuffle` when shared memory is full.
                    if self.can_use_fast_mma_scratchpad() {
                        self.emit_mma_tier2_baseline(a_mat, b_mat, c_mat, out)?
                    } else {
                        self.emit_mma_tier1_subgroups(a_mat, b_mat, c_mat, out)?
                    }
                }
                SubgroupMatrixTier::Baseline => {
                    self.emit_mma_tier2_baseline(a_mat, b_mat, c_mat, out)?
                }
            };
            if let Some(r) = result {
                self.bind_val(r, res, out);
            }
            return Ok(());
        }

        Err(AirError::Lower(format!(
            "unsupported simdgroup_matrix_8x8 intrinsic '{name}'"
        )))
    }

    /// Tier 0 (`SubgroupMatrix`): hardware-native `chromium_experimental_subgroup_matrix`
    /// validated via Naga `CooperativeMatrix` IR (`subgroupMatrixLoad` +
    /// `subgroupMatrixMultiplyAccumulate` + `subgroupMatrixStore`) using a compact 1 KB
    /// reused per-simdgroup workgroup staging tile.
    fn emit_mma_tier0_subgroup_matrix(
        &mut self,
        a_mat: naga::Handle<naga::Expression>,
        b_mat: naga::Handle<naga::Expression>,
        c_mat: Option<naga::Handle<naga::Expression>>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        self.used_capabilities |= naga::valid::Capabilities::COOPERATIVE_MATRIX;
        let stage_gv = self.get_or_create_sgm_stage_var()?;
        let stage_base = self.add_pre_emit(naga::Expression::GlobalVariable(stage_gv));

        let sg = self.ensure_naga_builtin_arg(AirBuiltin::SubgroupId)?;
        let c192 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(192)));
        let c64 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(64)));
        let c128 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(128)));
        let c8 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(8)));
        let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
        let sg_base = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Multiply,
                left: sg,
                right: c192,
            },
        );
        let b_tile_off = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: sg_base,
                right: c64,
            },
        );
        let c_tile_off = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: sg_base,
                right: c128,
            },
        );
        let (_, _, row, col0) = self.emit_sg32_morton_coords(true, out)?;
        let row8 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Multiply,
                left: row,
                right: c8,
            },
        );
        let rc0 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: row8,
                right: col0,
            },
        );

        let a_idx0 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: sg_base,
                right: rc0,
            },
        );
        let a_idx1 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: a_idx0,
                right: c1,
            },
        );
        let b_idx0 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: b_tile_off,
                right: rc0,
            },
        );
        let b_idx1 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: b_idx0,
                right: c1,
            },
        );
        let c_idx0 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: c_tile_off,
                right: rc0,
            },
        );
        let c_idx1 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: c_idx0,
                right: c1,
            },
        );

        let pa0 = self.emit_expr(
            out,
            naga::Expression::Access {
                base: stage_base,
                index: a_idx0,
            },
        );
        let pa1 = self.emit_expr(
            out,
            naga::Expression::Access {
                base: stage_base,
                index: a_idx1,
            },
        );
        let pb0 = self.emit_expr(
            out,
            naga::Expression::Access {
                base: stage_base,
                index: b_idx0,
            },
        );
        let pb1 = self.emit_expr(
            out,
            naga::Expression::Access {
                base: stage_base,
                index: b_idx1,
            },
        );
        let pc0 = self.emit_expr(
            out,
            naga::Expression::Access {
                base: stage_base,
                index: c_idx0,
            },
        );
        let pc1 = self.emit_expr(
            out,
            naga::Expression::Access {
                base: stage_base,
                index: c_idx1,
            },
        );
        let a_tile_ptr = self.emit_expr(
            out,
            naga::Expression::Access {
                base: stage_base,
                index: sg_base,
            },
        );
        let b_tile_ptr = self.emit_expr(
            out,
            naga::Expression::Access {
                base: stage_base,
                index: b_tile_off,
            },
        );
        let c_tile_ptr = self.emit_expr(
            out,
            naga::Expression::Access {
                base: stage_base,
                index: c_tile_off,
            },
        );

        let emit_barrier = |out: &mut naga::Block| {
            out.push(
                naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
                naga::Span::UNDEFINED,
            );
        };

        // Stage ONLY A and B into their disjoint per-simdgroup tiles before Barrier #1.
        // Keeping C in registers (`d = c + coopMul(A, B, 0)`) avoids staging C into shared
        // memory, eliminates `subgroupMatrixLoad(C)`, and makes the trailing WAR barrier on
        // `c_tile` mathematically redundant (Barrier #1 of the next MMA separates reads of
        // `c_tile` from the next `subgroupMatrixStore(c_tile)`, cutting 3 -> 2 barriers/MMA).
        let a0 = self.emit_expr(out, naga::Expression::AccessIndex { base: a_mat, index: 0 });
        let a1 = self.emit_expr(out, naga::Expression::AccessIndex { base: a_mat, index: 1 });
        let b0 = self.emit_expr(out, naga::Expression::AccessIndex { base: b_mat, index: 0 });
        let b1 = self.emit_expr(out, naga::Expression::AccessIndex { base: b_mat, index: 1 });
        out.push(
            naga::Statement::Store {
                pointer: pa0,
                value: a0,
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::Store {
                pointer: pa1,
                value: a1,
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::Store {
                pointer: pb0,
                value: b0,
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::Store {
                pointer: pb1,
                value: b1,
            },
            naga::Span::UNDEFINED,
        );
        emit_barrier(out);

        let ma = self.emit_expr(
            out,
            naga::Expression::CooperativeLoad {
                columns: naga::CooperativeSize::Eight,
                rows: naga::CooperativeSize::Eight,
                role: naga::CooperativeRole::A,
                data: naga::CooperativeData {
                    pointer: a_tile_ptr,
                    stride: c8,
                    row_major: true,
                },
            },
        );
        let mb = self.emit_expr(
            out,
            naga::Expression::CooperativeLoad {
                columns: naga::CooperativeSize::Eight,
                rows: naga::CooperativeSize::Eight,
                role: naga::CooperativeRole::B,
                data: naga::CooperativeData {
                    pointer: b_tile_ptr,
                    stride: c8,
                    row_major: true,
                },
            },
        );
        let ty_c = add_type(
            &mut self.module,
            naga::TypeInner::CooperativeMatrix {
                columns: naga::CooperativeSize::Eight,
                rows: naga::CooperativeSize::Eight,
                scalar: naga::Scalar::F32,
                role: naga::CooperativeRole::C,
            },
            None,
        );
        let mc = self.add_pre_emit(naga::Expression::ZeroValue(ty_c));

        // Hardware subgroup matrix multiply + store product into C tile.
        let md = self.emit_expr(
            out,
            naga::Expression::CooperativeMultiplyAdd {
                a: ma,
                b: mb,
                c: mc,
            },
        );
        out.push(
            naga::Statement::CooperativeStore {
                target: md,
                data: naga::CooperativeData {
                    pointer: c_tile_ptr,
                    stride: c8,
                    row_major: true,
                },
            },
            naga::Span::UNDEFINED,
        );
        emit_barrier(out);

        let p0 = self.emit_expr(out, naga::Expression::Load { pointer: pc0 });
        let p1 = self.emit_expr(out, naga::Expression::Load { pointer: pc1 });
        let prod = self.emit_expr(
            out,
            naga::Expression::Compose {
                ty: self.ty_vec2_f32,
                components: vec![p0, p1],
            },
        );
        if let Some(cm) = c_mat {
            Ok(self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: cm,
                    right: prod,
                },
            ))
        } else {
            Ok(prod)
        }
    }

    /// Tier 1 (`Subgroups`): zero-shared-memory, zero-barrier register-tiled 8x8 MMA using
    /// vectorized `vec2<f32>` `subgroupShuffle` (12 shuffles instead of 24) with step-by-step
    /// accumulator updates that terminate shuffled operand live ranges immediately.
    fn emit_mma_tier1_subgroups(
        &mut self,
        a_mat: naga::Handle<naga::Expression>,
        b_mat: naga::Handle<naga::Expression>,
        c_mat: Option<naga::Handle<naga::Expression>>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
        let sg_id = self.ensure_naga_builtin_arg(AirBuiltin::SubgroupLocalInvocationId)?;
        let c_mask_base =
            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(SG32_BASE_MASK)));
        let c31 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(SG32_LANE_MASK)));
        let c22 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(22)));
        let c9 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(9)));

        // Isolate 32-lane simdgroups on both 32-lane (Apple/NVIDIA) and 64-lane (AMD) GPUs.
        let sg_base = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: sg_id,
                right: c_mask_base,
            },
        );
        let lane = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: sg_id,
                right: c31,
            },
        );
        // `row_bits` preserves lane bits [4, 2, 1] (row index); `col_bits` preserves [3, 0] (col/2).
        let row_bits = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: lane,
                right: c22,
            },
        );
        let row_base = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::InclusiveOr,
                left: sg_base,
                right: row_bits,
            },
        );
        let col_bits = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: lane,
                right: c9,
            },
        );
        let col_base = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::InclusiveOr,
                left: sg_base,
                right: col_bits,
            },
        );

        let acc_lv = self.get_or_create_mma_acc_var();
        let acc_ptr = self.add_pre_emit(naga::Expression::LocalVariable(acc_lv));
        let acc_init = c_mat.unwrap_or_else(|| {
            self.add_pre_emit(naga::Expression::ZeroValue(self.ty_vec2_f32))
        });
        out.push(
            naga::Statement::Store {
                pointer: acc_ptr,
                value: acc_init,
            },
            naga::Span::UNDEFINED,
        );

        // Precomputed Morton column-pair bits (4 pairs -> 8 k-steps) and row bits for k = 0..8.
        const K_COL_PAIR_BITS: [u32; 4] = [0, 1, 8, 9];
        const K_ROW_BITS: [u32; 8] = [0, 2, 4, 6, 16, 18, 20, 22];

        for (p, &col_pair_bits) in K_COL_PAIR_BITS.iter().enumerate() {
            let a_lane = if col_pair_bits == 0 {
                row_base
            } else {
                let kb =
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(col_pair_bits)));
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: row_base,
                        right: kb,
                    },
                )
            };
            let a_pair = self.add_pre_emit(naga::Expression::SubgroupOperationResult {
                ty: self.ty_vec2_f32,
            });
            out.push(
                naga::Statement::SubgroupGather {
                    mode: naga::GatherMode::Shuffle(a_lane),
                    argument: a_mat,
                    result: a_pair,
                },
                naga::Span::UNDEFINED,
            );

            for sub in 0..2u32 {
                let k = p * 2 + sub as usize;
                let b_lane = if K_ROW_BITS[k] == 0 {
                    col_base
                } else {
                    let kb = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        K_ROW_BITS[k],
                    )));
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: col_base,
                            right: kb,
                        },
                    )
                };
                let bk = self.add_pre_emit(naga::Expression::SubgroupOperationResult {
                    ty: self.ty_vec2_f32,
                });
                out.push(
                    naga::Statement::SubgroupGather {
                        mode: naga::GatherMode::Shuffle(b_lane),
                        argument: b_mat,
                        result: bk,
                    },
                    naga::Span::UNDEFINED,
                );
                let ak = self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: a_pair,
                        index: sub,
                    },
                );
                let ak_vec = self.emit_expr(
                    out,
                    naga::Expression::Splat {
                        size: naga::VectorSize::Bi,
                        value: ak,
                    },
                );
                let cur_acc = self.emit_expr(out, naga::Expression::Load { pointer: acc_ptr });
                let next_acc = self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Fma,
                        arg: ak_vec,
                        arg1: Some(bk),
                        arg2: Some(cur_acc),
                        arg3: None,
                    },
                );
                out.push(
                    naga::Statement::Store {
                        pointer: acc_ptr,
                        value: next_acc,
                    },
                    naga::Span::UNDEFINED,
                );
            }
        }

        Ok(self.emit_expr(out, naga::Expression::Load { pointer: acc_ptr }))
    }

    /// Universal bank-conflict-free `vec2<f32>` workgroup-scratchpad 8x8 MMA (used by
    /// Baseline and as the Subgroups fast path whenever it fits within WebGPU's 16 KiB workgroup
    /// budget):
    /// - `PingPong`: 2 alternating A+B slots (144 `vec2<f32>`/sg) -> **1 `workgroupBarrier()`/MMA**!
    /// - `DualTile`: single A+B slot (72 `vec2<f32>`/sg) -> 2 `workgroupBarrier()`/MMA.
    /// - `SingleTile`: compact reused slot (40 `vec2<f32>`/sg) -> 4 `workgroupBarrier()`/MMA.
    fn emit_mma_tier2_baseline(
        &mut self,
        a_mat: naga::Handle<naga::Expression>,
        b_mat: naga::Handle<naga::Expression>,
        c_mat: Option<naga::Handle<naga::Expression>>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let (scratch_gv, mode) = self.get_or_create_mma_scratch_var()?;
        let scratch_base = self.add_pre_emit(naga::Expression::GlobalVariable(scratch_gv));
        let acc_lv = self.get_or_create_mma_acc_var();
        let acc_ptr = self.add_pre_emit(naga::Expression::LocalVariable(acc_lv));

        let lid = self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?;
        let c5 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(5)));
        let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
        let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
        let sg = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: lid,
                right: c5,
            },
        );
        let (_, lane, row, _) = self.emit_sg32_morton_coords(false, out)?;
        // `cp = col0 >> 1 = ((lane & 8u) >> 2u) | (lane & 1u)` in `0..4`.
        let c8 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(8)));
        let cp_hi = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: lane,
                right: c8,
            },
        );
        let cp_hi_s = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: cp_hi,
                right: c2,
            },
        );
        let cp_lo = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: lane,
                right: c1,
            },
        );
        let cp = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::InclusiveOr,
                left: cp_hi_s,
                right: cp_lo,
            },
        );

        let sg_stride = match mode {
            MmaScratchMode::PingPong => 144u32,
            MmaScratchMode::DualTile => 72u32,
            MmaScratchMode::SingleTile => 40u32,
        };
        let c_sg_stride =
            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(sg_stride)));
        let sg_base_off = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Multiply,
                left: sg,
                right: c_sg_stride,
            },
        );
        let (sg_off, slot_toggle) = if mode == MmaScratchMode::PingPong {
            let slot_lv = self.get_or_create_mma_slot_var();
            let slot_ptr = self.add_pre_emit(naga::Expression::LocalVariable(slot_lv));
            let cur_slot = self.emit_expr(out, naga::Expression::Load { pointer: slot_ptr });
            let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
            let c72 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(72)));
            let slot_nz = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::NotEqual,
                    left: cur_slot,
                    right: c0,
                },
            );
            let slot_off = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: slot_nz,
                    accept: c72,
                    reject: c0,
                },
            );
            let off = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: sg_base_off,
                    right: slot_off,
                },
            );
            (off, Some((slot_ptr, cur_slot)))
        } else {
            (sg_base_off, None)
        };
        let row5 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Multiply,
                left: row,
                right: c5,
            },
        );
        let a_row_base = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: sg_off,
                right: row5,
            },
        );
        let a_st_idx = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: a_row_base,
                right: cp,
            },
        );
        let a_st_ptr = self.emit_expr(
            out,
            naga::Expression::Access {
                base: scratch_base,
                index: a_st_idx,
            },
        );

        let acc_init = c_mat.unwrap_or_else(|| {
            self.add_pre_emit(naga::Expression::ZeroValue(self.ty_vec2_f32))
        });

        if matches!(mode, MmaScratchMode::PingPong | MmaScratchMode::DualTile) {
            // Dual-tile layout per simdgroup (72 vec2<f32> = 576 bytes):
            //   A tile: [0..40)  stride-5 vec2<f32> (zero bank conflicts on 8-row read)
            //   B tile: [40..72) stride-4 vec2<f32> (zero bank conflicts on 4-col broadcast read)
            // Stage BOTH A and B before ONE barrier, compute with step-by-step FMA, ONE trailing barrier.
            let c40 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(40)));
            let b_base = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: sg_off,
                    right: c40,
                },
            );
            let row4 = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::ShiftLeft,
                    left: row,
                    right: c2,
                },
            );
            let b_row_base = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: b_base,
                    right: row4,
                },
            );
            let b_st_idx = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: b_row_base,
                    right: cp,
                },
            );
            let b_st_ptr = self.emit_expr(
                out,
                naga::Expression::Access {
                    base: scratch_base,
                    index: b_st_idx,
                },
            );
            out.push(
                naga::Statement::Store {
                    pointer: a_st_ptr,
                    value: a_mat,
                },
                naga::Span::UNDEFINED,
            );
            out.push(
                naga::Statement::Store {
                    pointer: b_st_ptr,
                    value: b_mat,
                },
                naga::Span::UNDEFINED,
            );
            out.push(
                naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
                naga::Span::UNDEFINED,
            );

            let b_col_base = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: b_base,
                    right: cp,
                },
            );
            out.push(
                naga::Statement::Store {
                    pointer: acc_ptr,
                    value: acc_init,
                },
                naga::Span::UNDEFINED,
            );

            for p in 0..4u32 {
                let a_idx = if p == 0 {
                    a_row_base
                } else {
                    let cp_lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(p)));
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: a_row_base,
                            right: cp_lit,
                        },
                    )
                };
                let ap_ptr = self.emit_expr(
                    out,
                    naga::Expression::Access {
                        base: scratch_base,
                        index: a_idx,
                    },
                );
                let ap = self.emit_expr(out, naga::Expression::Load { pointer: ap_ptr });

                for sub in 0..2u32 {
                    let k = p * 2 + sub;
                    let b_idx = if k == 0 {
                        b_col_base
                    } else {
                        let k4 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                            k * 4,
                        )));
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Add,
                                left: b_col_base,
                                right: k4,
                            },
                        )
                    };
                    let bp = self.emit_expr(
                        out,
                        naga::Expression::Access {
                            base: scratch_base,
                            index: b_idx,
                        },
                    );
                    let bk = self.emit_expr(out, naga::Expression::Load { pointer: bp });
                    let ak = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: ap,
                            index: sub,
                        },
                    );
                    let ak_vec = self.emit_expr(
                        out,
                        naga::Expression::Splat {
                            size: naga::VectorSize::Bi,
                            value: ak,
                        },
                    );
                    let cur_acc =
                        self.emit_expr(out, naga::Expression::Load { pointer: acc_ptr });
                    let next_acc = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Fma,
                            arg: ak_vec,
                            arg1: Some(bk),
                            arg2: Some(cur_acc),
                            arg3: None,
                        },
                    );
                    out.push(
                        naga::Statement::Store {
                            pointer: acc_ptr,
                            value: next_acc,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
            }
            if let Some((slot_ptr, cur_slot)) = slot_toggle {
                // Ping-pong mode: flip parity so the next MMA writes the disjoint alternate slot.
                // That next MMA's pre-read barrier guarantees all lanes finished reading this slot
                // before it can ever be reused, eliminating the trailing WAR barrier completely!
                let next_slot = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ExclusiveOr,
                        left: cur_slot,
                        right: c1,
                    },
                );
                out.push(
                    naga::Statement::Store {
                        pointer: slot_ptr,
                        value: next_slot,
                    },
                    naga::Span::UNDEFINED,
                );
            } else {
                out.push(
                    naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
                    naga::Span::UNDEFINED,
                );
            }
            return Ok(self.emit_expr(out, naga::Expression::Load { pointer: acc_ptr }));
        }

        // Single-tile fallback (40 vec2<f32>/sg, stride-5): stage A, read row, stage B, FMA.
        out.push(
            naga::Statement::Store {
                pointer: a_st_ptr,
                value: a_mat,
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
            naga::Span::UNDEFINED,
        );
        let mut a_pairs = [a_mat; 4];
        for (p, slot) in a_pairs.iter_mut().enumerate() {
            let idx = if p == 0 {
                a_row_base
            } else {
                let cp_lit =
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(p as u32)));
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: a_row_base,
                        right: cp_lit,
                    },
                )
            };
            let ptr = self.emit_expr(
                out,
                naga::Expression::Access {
                    base: scratch_base,
                    index: idx,
                },
            );
            *slot = self.emit_expr(out, naga::Expression::Load { pointer: ptr });
        }
        out.push(
            naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::Store {
                pointer: a_st_ptr,
                value: b_mat,
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
            naga::Span::UNDEFINED,
        );
        let b_col_base = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: sg_off,
                right: cp,
            },
        );
        out.push(
            naga::Statement::Store {
                pointer: acc_ptr,
                value: acc_init,
            },
            naga::Span::UNDEFINED,
        );
        for (p, &ap) in a_pairs.iter().enumerate() {
            for sub in 0..2u32 {
                let k = (p as u32) * 2 + sub;
                let b_idx = if k == 0 {
                    b_col_base
                } else {
                    let k5 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        k * 5,
                    )));
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: b_col_base,
                            right: k5,
                        },
                    )
                };
                let bp = self.emit_expr(
                    out,
                    naga::Expression::Access {
                        base: scratch_base,
                        index: b_idx,
                    },
                );
                let bk = self.emit_expr(out, naga::Expression::Load { pointer: bp });
                let ak = self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: ap,
                        index: sub,
                    },
                );
                let ak_vec = self.emit_expr(
                    out,
                    naga::Expression::Splat {
                        size: naga::VectorSize::Bi,
                        value: ak,
                    },
                );
                let cur_acc = self.emit_expr(out, naga::Expression::Load { pointer: acc_ptr });
                let next_acc = self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Fma,
                        arg: ak_vec,
                        arg1: Some(bk),
                        arg2: Some(cur_acc),
                        arg3: None,
                    },
                );
                out.push(
                    naga::Statement::Store {
                        pointer: acc_ptr,
                        value: next_acc,
                    },
                    naga::Span::UNDEFINED,
                );
            }
        }
        out.push(
            naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
            naga::Span::UNDEFINED,
        );
        Ok(self.emit_expr(out, naga::Expression::Load { pointer: acc_ptr }))
    }

    /// Lazily allocate the compact reused workgroup scratchpad (`wg_total` u32 words, max 4 KiB)
    /// for pure Tier 2 (Baseline) subgroup and quadgroup emulation without `enable subgroups;`.
    fn get_or_create_sg_emul_var(
        &mut self,
    ) -> Result<naga::Handle<naga::GlobalVariable>, AirError> {
        if let Some(gv) = self.sg_emul_var {
            return Ok(gv);
        }
        let wg_total = self.options.workgroup_size[0]
            .saturating_mul(self.options.workgroup_size[1])
            .saturating_mul(self.options.workgroup_size[2])
            .max(1);
        let bytes = wg_total
            .checked_mul(4)
            .ok_or_else(|| AirError::Lower("subgroup scratchpad byte size overflow".to_string()))?;
        self.total_workgroup_bytes = self
            .total_workgroup_bytes
            .checked_add(bytes)
            .ok_or_else(|| AirError::Lower("total workgroup size overflow".to_string()))?;
        if self.total_workgroup_bytes > MAX_WORKGROUP_BYTES {
            return Err(AirError::Lower(format!(
                "Baseline subgroup scratchpad pushes total workgroup memory past {MAX_WORKGROUP_BYTES} bytes"
            )));
        }
        let arr_ty = add_type(
            &mut self.module,
            naga::TypeInner::Array {
                base: self.ty_u32,
                size: naga::ArraySize::Constant(NonZeroU32::new(wg_total).expect("non-zero")),
                stride: 4,
            },
            None,
        );
        let gv = self.module.global_variables.append(
            naga::GlobalVariable {
                name: Some("_air2_sg_emul".to_string()),
                space: naga::AddressSpace::WorkGroup,
                binding: None,
                ty: arr_ty,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            naga::Span::UNDEFINED,
        );
        self.sg_emul_var = Some(gv);
        Ok(gv)
    }

    fn workgroup_total_threads(&self) -> u32 {
        self.options.workgroup_size[0]
            .saturating_mul(self.options.workgroup_size[1])
            .saturating_mul(self.options.workgroup_size[2])
            .max(1)
    }

    fn pack_scalar_to_u32(
        &mut self,
        val: naga::Handle<naga::Expression>,
        scalar: naga::Scalar,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        match scalar.kind {
            naga::ScalarKind::Uint => val,
            naga::ScalarKind::Sint | naga::ScalarKind::Float => {
                self.bitcast_kind(val, naga::ScalarKind::Uint, out)
            }
            naga::ScalarKind::Bool => {
                let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: val,
                        accept: c1,
                        reject: c0,
                    },
                )
            }
            _ => val,
        }
    }

    fn unpack_u32_to_scalar(
        &mut self,
        word: naga::Handle<naga::Expression>,
        scalar: naga::Scalar,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        match scalar.kind {
            naga::ScalarKind::Uint => word,
            naga::ScalarKind::Sint => self.bitcast_kind(word, naga::ScalarKind::Sint, out),
            naga::ScalarKind::Float => self.bitcast_kind(word, naga::ScalarKind::Float, out),
            naga::ScalarKind::Bool => {
                let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::NotEqual,
                        left: word,
                        right: c0,
                    },
                )
            }
            _ => word,
        }
    }

    fn emit_sg_emul_shuffle_scalar(
        &mut self,
        val: naga::Handle<naga::Expression>,
        scalar: naga::Scalar,
        src_idx: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let gv = self.get_or_create_sg_emul_var()?;
        let scratch_base = self.add_pre_emit(naga::Expression::GlobalVariable(gv));
        let local_idx = self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?;
        let word = self.pack_scalar_to_u32(val, scalar, out);

        let dst_ptr = self.emit_expr(
            out,
            naga::Expression::Access {
                base: scratch_base,
                index: local_idx,
            },
        );
        out.push(
            naga::Statement::Store {
                pointer: dst_ptr,
                value: word,
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
            naga::Span::UNDEFINED,
        );

        let src_ptr = self.emit_expr(
            out,
            naga::Expression::Access {
                base: scratch_base,
                index: src_idx,
            },
        );
        let loaded = self.emit_expr(out, naga::Expression::Load { pointer: src_ptr });
        // Trailing barrier guarantees no WAR race with the next emulated subgroup call
        // reusing `_air2_sg_emul`.
        out.push(
            naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
            naga::Span::UNDEFINED,
        );
        Ok(self.unpack_u32_to_scalar(loaded, scalar, out))
    }

    fn emit_sg_emul_shuffle(
        &mut self,
        val: naga::Handle<naga::Expression>,
        nty: naga::Handle<naga::Type>,
        src_idx: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        match self.module.types[nty].inner {
            naga::TypeInner::Scalar(scalar) => {
                self.emit_sg_emul_shuffle_scalar(val, scalar, src_idx, out)
            }
            naga::TypeInner::Vector { size, scalar } => {
                let n = size as u32;
                let mut comps = Vec::with_capacity(n as usize);
                for i in 0..n {
                    let c = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: val,
                            index: i,
                        },
                    );
                    comps.push(self.emit_sg_emul_shuffle_scalar(c, scalar, src_idx, out)?);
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
                "unsupported type for Baseline subgroup shuffle emulation".to_string(),
            )),
        }
    }

    fn emit_sg_emul_identity_scalar(
        &mut self,
        op: naga::SubgroupOperation,
        scalar: naga::Scalar,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        match (op, scalar.kind) {
            (naga::SubgroupOperation::Add | naga::SubgroupOperation::Or | naga::SubgroupOperation::Xor, naga::ScalarKind::Float) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)))
            }
            (naga::SubgroupOperation::Add | naga::SubgroupOperation::Or | naga::SubgroupOperation::Xor, naga::ScalarKind::Sint) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::I32(0)))
            }
            (naga::SubgroupOperation::Add | naga::SubgroupOperation::Or | naga::SubgroupOperation::Xor, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)))
            }
            (naga::SubgroupOperation::Mul, naga::ScalarKind::Float) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(1.0)))
            }
            (naga::SubgroupOperation::Mul, naga::ScalarKind::Sint) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::I32(1)))
            }
            (naga::SubgroupOperation::Mul, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)))
            }
            (naga::SubgroupOperation::And, naga::ScalarKind::Sint) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::I32(-1)))
            }
            (naga::SubgroupOperation::And, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(u32::MAX)))
            }
            (naga::SubgroupOperation::Any, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(false)))
            }
            (naga::SubgroupOperation::All, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(true)))
            }
            (naga::SubgroupOperation::Min, naga::ScalarKind::Float) => {
                self.emit_f32_lit(f32::INFINITY, out)
            }
            (naga::SubgroupOperation::Min, naga::ScalarKind::Sint) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::I32(i32::MAX)))
            }
            (naga::SubgroupOperation::Min, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(u32::MAX)))
            }
            (naga::SubgroupOperation::Max, naga::ScalarKind::Float) => {
                self.emit_f32_lit(f32::NEG_INFINITY, out)
            }
            (naga::SubgroupOperation::Max, naga::ScalarKind::Sint) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::I32(i32::MIN)))
            }
            (naga::SubgroupOperation::Max, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)))
            }
        }
    }

    fn emit_sg_emul_combine_scalar(
        &mut self,
        op: naga::SubgroupOperation,
        a: naga::Handle<naga::Expression>,
        b: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        match op {
            naga::SubgroupOperation::Add => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: a,
                    right: b,
                },
            ),
            naga::SubgroupOperation::Mul => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: a,
                    right: b,
                },
            ),
            naga::SubgroupOperation::And | naga::SubgroupOperation::All => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: a,
                    right: b,
                },
            ),
            naga::SubgroupOperation::Or | naga::SubgroupOperation::Any => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::InclusiveOr,
                    left: a,
                    right: b,
                },
            ),
            naga::SubgroupOperation::Xor => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::ExclusiveOr,
                    left: a,
                    right: b,
                },
            ),
            naga::SubgroupOperation::Min => self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Min,
                    arg: a,
                    arg1: Some(b),
                    arg2: None,
                    arg3: None,
                },
            ),
            naga::SubgroupOperation::Max => self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Max,
                    arg: a,
                    arg1: Some(b),
                    arg2: None,
                    arg3: None,
                },
            ),
        }
    }

    fn emit_sg_emul_collective_scalar(
        &mut self,
        op: naga::SubgroupOperation,
        collective_op: naga::CollectiveOperation,
        raw_val: naga::Handle<naga::Expression>,
        scalar: naga::Scalar,
        group_width: u32,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let gv = self.get_or_create_sg_emul_var()?;
        let scratch_base = self.add_pre_emit(naga::Expression::GlobalVariable(gv));
        let local_idx = self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?;
        let wg_total = self.workgroup_total_threads();
        let lane_mask = group_width - 1;
        let base_mask = !lane_mask;

        // Under a non-uniform predicate, inactive lanes contribute the algebraic identity so
        // reductions and scans match active-lane subgroup semantics exactly.
        let eff_val = if let Some(pred) = self.active_pred {
            let ident = self.emit_sg_emul_identity_scalar(op, scalar, out);
            self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: pred,
                    accept: raw_val,
                    reject: ident,
                },
            )
        } else {
            raw_val
        };

        let word = self.pack_scalar_to_u32(eff_val, scalar, out);
        let my_ptr = self.emit_expr(
            out,
            naga::Expression::Access {
                base: scratch_base,
                index: local_idx,
            },
        );
        out.push(
            naga::Statement::Store {
                pointer: my_ptr,
                value: word,
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
            naga::Span::UNDEFINED,
        );

        // For Any/All, accumulate packed 0u/1u values in u32 for compact bitwise AND/OR.
        let acc_scalar = if matches!(op, naga::SubgroupOperation::Any | naga::SubgroupOperation::All)
        {
            naga::Scalar::U32
        } else {
            scalar
        };

        if matches!(collective_op, naga::CollectiveOperation::Reduce) {
            // Parallel log2(group_width) pairwise tree reduction (`stride = 1, 2, 4, ...`).
            // Matches hardware pairwise SIMD reduction trees, requires zero local loop vars,
            // and keeps every `workgroupBarrier()` strictly workgroup-uniform.
            let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
            let needs_bounds = !wg_total.is_multiple_of(group_width);
            let wg_lit = if needs_bounds {
                Some(self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(wg_total))))
            } else {
                None
            };
            let mut stride = 1u32;
            while stride < group_width && stride < wg_total {
                let stage_mask = (stride << 1) - 1;
                let sm_lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(stage_mask)));
                let st_lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(stride)));
                let rem = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: local_idx,
                        right: sm_lit,
                    },
                );
                let is_pair_root = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Equal,
                        left: rem,
                        right: c0,
                    },
                );
                let partner_idx = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: local_idx,
                        right: st_lit,
                    },
                );
                let cond = if let Some(wg_l) = wg_lit {
                    let in_bounds = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Less,
                            left: partner_idx,
                            right: wg_l,
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::LogicalAnd,
                            left: is_pair_root,
                            right: in_bounds,
                        },
                    )
                } else {
                    is_pair_root
                };
                let mut combine_blk = naga::Block::new();
                let lhs_word = self.emit_expr(&mut combine_blk, naga::Expression::Load { pointer: my_ptr });
                let partner_ptr = self.emit_expr(
                    &mut combine_blk,
                    naga::Expression::Access {
                        base: scratch_base,
                        index: partner_idx,
                    },
                );
                let rhs_word = self.emit_expr(&mut combine_blk, naga::Expression::Load { pointer: partner_ptr });
                let lhs_val = self.unpack_u32_to_scalar(lhs_word, acc_scalar, &mut combine_blk);
                let rhs_val = self.unpack_u32_to_scalar(rhs_word, acc_scalar, &mut combine_blk);
                let combined = self.emit_sg_emul_combine_scalar(op, lhs_val, rhs_val, &mut combine_blk);
                let combined_word = self.pack_scalar_to_u32(combined, acc_scalar, &mut combine_blk);
                combine_blk.push(
                    naga::Statement::Store {
                        pointer: my_ptr,
                        value: combined_word,
                    },
                    naga::Span::UNDEFINED,
                );
                out.push(
                    naga::Statement::If {
                        condition: cond,
                        accept: combine_blk,
                        reject: naga::Block::new(),
                    },
                    naga::Span::UNDEFINED,
                );
                out.push(
                    naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
                    naga::Span::UNDEFINED,
                );
                stride <<= 1;
            }
            let bmask = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(base_mask)));
            let read_idx = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: local_idx,
                    right: bmask,
                },
            );
            let read_ptr = self.emit_expr(
                out,
                naga::Expression::Access {
                    base: scratch_base,
                    index: read_idx,
                },
            );
            let res_word = self.emit_expr(out, naga::Expression::Load { pointer: read_ptr });
            out.push(
                naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
                naga::Span::UNDEFINED,
            );
            return Ok(self.unpack_u32_to_scalar(res_word, scalar, out));
        }

        let acc_ty = match acc_scalar.kind {
            naga::ScalarKind::Uint => self.ty_u32,
            naga::ScalarKind::Float => self.ty_f32,
            naga::ScalarKind::Sint => {
                add_type(&mut self.module, naga::TypeInner::Scalar(naga::Scalar::I32), None)
            }
            naga::ScalarKind::Bool => self.ty_bool,
            _ => self.ty_u32,
        };
        let acc_var = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_sg_acc".to_string()),
                ty: acc_ty,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        let idx_var = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_sg_i".to_string()),
                ty: self.ty_u32,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        let acc_ptr = self.add_pre_emit(naga::Expression::LocalVariable(acc_var));
        let idx_ptr = self.add_pre_emit(naga::Expression::LocalVariable(idx_var));

        let mask_lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(lane_mask)));
        let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
        let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
        let lane = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: local_idx,
                right: mask_lit,
            },
        );
        let is_lane0 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Equal,
                left: lane,
                right: c0,
            },
        );

        let mut lane0_blk = naga::Block::new();
        let gw_lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(group_width)));
        let sg_len = if wg_total.is_multiple_of(group_width) {
            gw_lit
        } else {
            let wg_lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(wg_total)));
            let rem = self.emit_expr(
                &mut lane0_blk,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Subtract,
                    left: wg_lit,
                    right: local_idx,
                },
            );
            self.emit_expr(
                &mut lane0_blk,
                naga::Expression::Math {
                    fun: naga::MathFunction::Min,
                    arg: gw_lit,
                    arg1: Some(rem),
                    arg2: None,
                    arg3: None,
                },
            )
        };

        let is_exclusive = matches!(collective_op, naga::CollectiveOperation::ExclusiveScan);
        let init_acc = self.emit_sg_emul_identity_scalar(op, acc_scalar, &mut lane0_blk);
        lane0_blk.push(
            naga::Statement::Store {
                pointer: acc_ptr,
                value: init_acc,
            },
            naga::Span::UNDEFINED,
        );
        lane0_blk.push(
            naga::Statement::Store {
                pointer: idx_ptr,
                value: c0,
            },
            naga::Span::UNDEFINED,
        );
        let mut loop_body = naga::Block::new();
        let cur_i = self.emit_expr(&mut loop_body, naga::Expression::Load { pointer: idx_ptr });
        let done = self.emit_expr(
            &mut loop_body,
            naga::Expression::Binary {
                op: naga::BinaryOperator::GreaterEqual,
                left: cur_i,
                right: sg_len,
            },
        );
        let mut brk = naga::Block::new();
        brk.push(naga::Statement::Break, naga::Span::UNDEFINED);
        loop_body.push(
            naga::Statement::If {
                condition: done,
                accept: brk,
                reject: naga::Block::new(),
            },
            naga::Span::UNDEFINED,
        );
        let slot_idx = self.emit_expr(
            &mut loop_body,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: local_idx,
                right: cur_i,
            },
        );
        let slot_ptr = self.emit_expr(
            &mut loop_body,
            naga::Expression::Access {
                base: scratch_base,
                index: slot_idx,
            },
        );
        let elem_word =
            self.emit_expr(&mut loop_body, naga::Expression::Load { pointer: slot_ptr });
        let elem_val = self.unpack_u32_to_scalar(elem_word, acc_scalar, &mut loop_body);
        let cur_acc = self.emit_expr(&mut loop_body, naga::Expression::Load { pointer: acc_ptr });
        let next_acc = self.emit_sg_emul_combine_scalar(op, cur_acc, elem_val, &mut loop_body);
        let write_val = if is_exclusive { cur_acc } else { next_acc };
        let write_word = self.pack_scalar_to_u32(write_val, acc_scalar, &mut loop_body);
        loop_body.push(
            naga::Statement::Store {
                pointer: slot_ptr,
                value: write_word,
            },
            naga::Span::UNDEFINED,
        );
        loop_body.push(
            naga::Statement::Store {
                pointer: acc_ptr,
                value: next_acc,
            },
            naga::Span::UNDEFINED,
        );
        let next_i = self.emit_expr(
            &mut loop_body,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: cur_i,
                right: c1,
            },
        );
        loop_body.push(
            naga::Statement::Store {
                pointer: idx_ptr,
                value: next_i,
            },
            naga::Span::UNDEFINED,
        );
        lane0_blk.push(
            naga::Statement::Loop {
                body: loop_body,
                continuing: naga::Block::new(),
                break_if: None,
            },
            naga::Span::UNDEFINED,
        );

        out.push(
            naga::Statement::If {
                condition: is_lane0,
                accept: lane0_blk,
                reject: naga::Block::new(),
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
            naga::Span::UNDEFINED,
        );

        let res_word = self.emit_expr(out, naga::Expression::Load { pointer: my_ptr });
        out.push(
            naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
            naga::Span::UNDEFINED,
        );
        Ok(self.unpack_u32_to_scalar(res_word, scalar, out))
    }

    fn emit_sg_emul_collective(
        &mut self,
        op: naga::SubgroupOperation,
        collective_op: naga::CollectiveOperation,
        val: naga::Handle<naga::Expression>,
        nty: naga::Handle<naga::Type>,
        group_width: u32,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        match self.module.types[nty].inner {
            naga::TypeInner::Scalar(scalar) => self.emit_sg_emul_collective_scalar(
                op,
                collective_op,
                val,
                scalar,
                group_width,
                out,
            ),
            naga::TypeInner::Vector { size, scalar } => {
                let n = size as u32;
                let mut comps = Vec::with_capacity(n as usize);
                for i in 0..n {
                    let c = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: val,
                            index: i,
                        },
                    );
                    comps.push(self.emit_sg_emul_collective_scalar(
                        op,
                        collective_op,
                        c,
                        scalar,
                        group_width,
                        out,
                    )?);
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
                "unsupported type for Baseline subgroup collective emulation".to_string(),
            )),
        }
    }

    fn emit_sg_emul_clamped_idx(
        &mut self,
        raw_idx: naga::Handle<naga::Expression>,
        local_idx: naga::Handle<naga::Expression>,
        group_width: u32,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let wg_total = self.workgroup_total_threads();
        if wg_total.is_multiple_of(group_width) {
            raw_idx
        } else {
            let wg_lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(wg_total)));
            let in_bounds = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Less,
                    left: raw_idx,
                    right: wg_lit,
                },
            );
            self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: in_bounds,
                    accept: raw_idx,
                    reject: local_idx,
                },
            )
        }
    }

    fn try_emit_quad_intrinsic(
        &mut self,
        name: &str,
        ret_ty: TypeId,
        args: &[ValueId],
        out: &mut naga::Block,
    ) -> Result<Option<naga::Handle<naga::Expression>>, AirError> {
        let stem = name.strip_prefix("air.quad_").unwrap_or("");
        let base = stem.split('.').next().unwrap_or("");
        let nty = self.lower_value_type(ret_ty)?;
        let baseline = self.options.effective_matrix_tier() == SubgroupMatrixTier::Baseline;

        if matches!(
            base,
            "sum" | "product" | "min" | "max" | "and" | "or" | "xor"
        ) {
            if baseline {
                let op = match base {
                    "sum" => naga::SubgroupOperation::Add,
                    "product" => naga::SubgroupOperation::Mul,
                    "min" => naga::SubgroupOperation::Min,
                    "max" => naga::SubgroupOperation::Max,
                    "and" => naga::SubgroupOperation::And,
                    "or" => naga::SubgroupOperation::Or,
                    "xor" => naga::SubgroupOperation::Xor,
                    _ => unreachable!(),
                };
                let raw_arg = self.eval_value(args[0], out)?;
                let is_signed_minmax = matches!(base, "min" | "max") && stem.contains(".s.");
                if is_signed_minmax {
                    let s_arg = self.as_signed(raw_arg, ret_ty, out)?;
                    let s_ty = self.signed_naga_type_like(ret_ty)?;
                    let res = self.emit_sg_emul_collective(
                        op,
                        naga::CollectiveOperation::Reduce,
                        s_arg,
                        s_ty,
                        4,
                        out,
                    )?;
                    let u = self.bitcast_kind(res, naga::ScalarKind::Uint, out);
                    return Ok(Some(self.mask_narrow_uint(u, ret_ty, out)?));
                }
                let res = self.emit_sg_emul_collective(
                    op,
                    naga::CollectiveOperation::Reduce,
                    raw_arg,
                    nty,
                    4,
                    out,
                )?;
                return Ok(Some(self.mask_narrow_uint(res, ret_ty, out)?));
            }
            self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
            let mut cur = self.eval_value(args[0], out)?;
            let is_signed_minmax = matches!(base, "min" | "max") && stem.contains(".s.");
            for mask in [1u32, 2u32] {
                let mask_lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(mask)));
                let peer = self.add_pre_emit(naga::Expression::SubgroupOperationResult { ty: nty });
                out.push(
                    naga::Statement::SubgroupGather {
                        mode: naga::GatherMode::ShuffleXor(mask_lit),
                        argument: cur,
                        result: peer,
                    },
                    naga::Span::UNDEFINED,
                );
                cur = match base {
                    "sum" => self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: cur,
                            right: peer,
                        },
                    ),
                    "product" => self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Multiply,
                            left: cur,
                            right: peer,
                        },
                    ),
                    "and" => self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: cur,
                            right: peer,
                        },
                    ),
                    "or" => self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: cur,
                            right: peer,
                        },
                    ),
                    "xor" => self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::ExclusiveOr,
                            left: cur,
                            right: peer,
                        },
                    ),
                    "min" | "max" => {
                        let fun = if base == "min" {
                            naga::MathFunction::Min
                        } else {
                            naga::MathFunction::Max
                        };
                        if is_signed_minmax {
                            let s0 = self.as_signed(cur, ret_ty, out)?;
                            let s1 = self.as_signed(peer, ret_ty, out)?;
                            let sm = self.emit_expr(
                                out,
                                naga::Expression::Math {
                                    fun,
                                    arg: s0,
                                    arg1: Some(s1),
                                    arg2: None,
                                    arg3: None,
                                },
                            );
                            let u = self.bitcast_kind(sm, naga::ScalarKind::Uint, out);
                            self.mask_narrow_uint(u, ret_ty, out)?
                        } else {
                            self.emit_expr(
                                out,
                                naga::Expression::Math {
                                    fun,
                                    arg: cur,
                                    arg1: Some(peer),
                                    arg2: None,
                                    arg3: None,
                                },
                            )
                        }
                    }
                    _ => unreachable!(),
                };
            }
            return Ok(Some(cur));
        }

        if base == "broadcast" && args.len() >= 2 {
            let argument = self.eval_value(args[0], out)?;
            let idx = self.eval_value(args[1], out)?;
            let mask_base = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(!3u32)));
            let mask_q = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(3u32)));
            if baseline {
                let local_idx = self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?;
                let qbase = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: local_idx,
                        right: mask_base,
                    },
                );
                let qoff = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: idx,
                        right: mask_q,
                    },
                );
                let raw_src = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: qbase,
                        right: qoff,
                    },
                );
                let src_idx = self.emit_sg_emul_clamped_idx(raw_src, local_idx, 4, out);
                return Ok(Some(
                    self.emit_sg_emul_shuffle(argument, nty, src_idx, out)?,
                ));
            }
            self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
            let lane = self.ensure_naga_builtin_arg(AirBuiltin::SubgroupLocalInvocationId)?;
            let qbase = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: lane,
                    right: mask_base,
                },
            );
            let qoff = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: idx,
                    right: mask_q,
                },
            );
            let target = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::InclusiveOr,
                    left: qbase,
                    right: qoff,
                },
            );
            let res = self.add_pre_emit(naga::Expression::SubgroupOperationResult { ty: nty });
            out.push(
                naga::Statement::SubgroupGather {
                    mode: naga::GatherMode::Shuffle(target),
                    argument,
                    result: res,
                },
                naga::Span::UNDEFINED,
            );
            return Ok(Some(res));
        }

        if base == "shuffle_xor" && args.len() >= 2 {
            let argument = self.eval_value(args[0], out)?;
            let idx = self.eval_value(args[1], out)?;
            let mask_q = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(3u32)));
            let qxor = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: idx,
                    right: mask_q,
                },
            );
            if baseline {
                let local_idx = self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?;
                let raw_src = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ExclusiveOr,
                        left: local_idx,
                        right: qxor,
                    },
                );
                let src_idx = self.emit_sg_emul_clamped_idx(raw_src, local_idx, 4, out);
                return Ok(Some(
                    self.emit_sg_emul_shuffle(argument, nty, src_idx, out)?,
                ));
            }
            self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
            let res = self.add_pre_emit(naga::Expression::SubgroupOperationResult { ty: nty });
            out.push(
                naga::Statement::SubgroupGather {
                    mode: naga::GatherMode::ShuffleXor(qxor),
                    argument,
                    result: res,
                },
                naga::Span::UNDEFINED,
            );
            return Ok(Some(res));
        }

        Ok(None)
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
        let baseline = self.options.effective_matrix_tier() == SubgroupMatrixTier::Baseline;

        // Subgroup ballot (`air.simd_ballot.i64` / `air.simd_ballot.*`).
        if base == "ballot" && !args.is_empty() {
            let pred = self.eval_bool(args[0], out)?;
            if baseline {
                let local_idx = self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?;
                let c31 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(31)));
                let lane = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: local_idx,
                        right: c31,
                    },
                );
                let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                let lane_bit = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: c1,
                        right: lane,
                    },
                );
                let contrib = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: pred,
                        accept: lane_bit,
                        reject: c0,
                    },
                );
                let mask = self.emit_sg_emul_collective(
                    naga::SubgroupOperation::Or,
                    naga::CollectiveOperation::Reduce,
                    contrib,
                    self.ty_u32,
                    32,
                    out,
                )?;
                return Ok(Some(mask));
            }
            self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
            let ballot = self.add_pre_emit(naga::Expression::SubgroupBallotResult);
            out.push(
                naga::Statement::SubgroupBallot {
                    predicate: Some(pred),
                    result: ballot,
                },
                naga::Span::UNDEFINED,
            );
            let low32 = self.emit_expr(
                out,
                naga::Expression::AccessIndex {
                    base: ballot,
                    index: 0,
                },
            );
            return Ok(Some(low32));
        }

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
            let raw_arg = if matches!(
                op,
                naga::SubgroupOperation::All | naga::SubgroupOperation::Any
            ) {
                self.eval_bool(args[0], out)?
            } else {
                self.eval_value(args[0], out)?
            };
            let signed_minmax =
                matches!(base, "min" | "max") && stem.contains(".s.");
            if baseline {
                if signed_minmax {
                    let s_arg = self.as_signed(raw_arg, ret_ty, out)?;
                    let s_ty = self.signed_naga_type_like(ret_ty)?;
                    let res = self.emit_sg_emul_collective(op, collective_op, s_arg, s_ty, 32, out)?;
                    let u = self.bitcast_kind(res, naga::ScalarKind::Uint, out);
                    return Ok(Some(self.mask_narrow_uint(u, ret_ty, out)?));
                }
                let res = self.emit_sg_emul_collective(op, collective_op, raw_arg, nty, 32, out)?;
                if matches!(self.air.get_type(ret_ty), Ok(AirType::Int(bits)) if *bits < 32 && *bits > 1) {
                    return Ok(Some(self.mask_narrow_uint(res, ret_ty, out)?));
                }
                return Ok(Some(res));
            }
            self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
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
        if baseline {
            let local_idx = self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?;
            let c31 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(31)));
            let c32 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(32)));
            let base_mask = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(!31u32)));
            let sg_base = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: local_idx,
                    right: base_mask,
                },
            );
            let lane = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: local_idx,
                    right: c31,
                },
            );
            match base {
                "broadcast_first" => {
                    let argument = self.eval_value(args[0], out)?;
                    return Ok(Some(
                        self.emit_sg_emul_shuffle(argument, nty, sg_base, out)?,
                    ));
                }
                "broadcast" | "shuffle" if args.len() >= 2 => {
                    let argument = self.eval_value(args[0], out)?;
                    let idx = self.eval_value(args[1], out)?;
                    let masked = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: idx,
                            right: c31,
                        },
                    );
                    let raw_src = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: sg_base,
                            right: masked,
                        },
                    );
                    let src_idx = self.emit_sg_emul_clamped_idx(raw_src, local_idx, 32, out);
                    return Ok(Some(
                        self.emit_sg_emul_shuffle(argument, nty, src_idx, out)?,
                    ));
                }
                "shuffle_xor" if args.len() >= 2 => {
                    let argument = self.eval_value(args[0], out)?;
                    let mask = self.eval_value(args[1], out)?;
                    let masked = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: mask,
                            right: c31,
                        },
                    );
                    let xored_lane = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::ExclusiveOr,
                            left: lane,
                            right: masked,
                        },
                    );
                    let raw_src = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: sg_base,
                            right: xored_lane,
                        },
                    );
                    let src_idx = self.emit_sg_emul_clamped_idx(raw_src, local_idx, 32, out);
                    return Ok(Some(
                        self.emit_sg_emul_shuffle(argument, nty, src_idx, out)?,
                    ));
                }
                "shuffle_down" if args.len() >= 2 => {
                    let argument = self.eval_value(args[0], out)?;
                    let delta = self.eval_value(args[1], out)?;
                    let delta_ok = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Less,
                            left: delta,
                            right: c32,
                        },
                    );
                    let target_lane = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: lane,
                            right: delta,
                        },
                    );
                    let lane_ok = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Less,
                            left: target_lane,
                            right: c32,
                        },
                    );
                    let in_sg = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: delta_ok,
                            right: lane_ok,
                        },
                    );
                    let cand_idx = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: local_idx,
                            right: delta,
                        },
                    );
                    let wg_total = self.workgroup_total_threads();
                    let in_bounds = if wg_total.is_multiple_of(32) {
                        in_sg
                    } else {
                        let wg_lit = self
                            .add_pre_emit(naga::Expression::Literal(naga::Literal::U32(wg_total)));
                        let wg_ok = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Less,
                                left: cand_idx,
                                right: wg_lit,
                            },
                        );
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::And,
                                left: in_sg,
                                right: wg_ok,
                            },
                        )
                    };
                    let src_idx = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: in_bounds,
                            accept: cand_idx,
                            reject: local_idx,
                        },
                    );
                    return Ok(Some(
                        self.emit_sg_emul_shuffle(argument, nty, src_idx, out)?,
                    ));
                }
                "shuffle_up" if args.len() >= 2 => {
                    let argument = self.eval_value(args[0], out)?;
                    let delta = self.eval_value(args[1], out)?;
                    let in_bounds = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::LessEqual,
                            left: delta,
                            right: lane,
                        },
                    );
                    let cand_idx = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Subtract,
                            left: local_idx,
                            right: delta,
                        },
                    );
                    let src_idx = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: in_bounds,
                            accept: cand_idx,
                            reject: local_idx,
                        },
                    );
                    return Ok(Some(
                        self.emit_sg_emul_shuffle(argument, nty, src_idx, out)?,
                    ));
                }
                "shuffle_and_fill_up" | "shuffle_and_fill_down" if args.len() >= 4 => {
                    let is_up = base == "shuffle_and_fill_up";
                    let data = self.eval_value(args[0], out)?;
                    let fill = self.eval_value(args[1], out)?;
                    let delta = self.eval_value(args[2], out)?;
                    let modulo_raw = self.eval_value(args[3], out)?;
                    let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                    let modulo = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Max,
                            arg: modulo_raw,
                            arg1: Some(c1),
                            arg2: None,
                            arg3: None,
                        },
                    );
                    let pos = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Modulo,
                            left: lane,
                            right: modulo,
                        },
                    );
                    let (use_fill, data_src_raw, fill_src_raw) = if is_up {
                        let uf = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Less,
                                left: pos,
                                right: delta,
                            },
                        );
                        let ds = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: lane,
                                right: delta,
                            },
                        );
                        let lm = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Add,
                                left: lane,
                                right: modulo,
                            },
                        );
                        let fs = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: lm,
                                right: delta,
                            },
                        );
                        (uf, ds, fs)
                    } else {
                        let pd = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Add,
                                left: pos,
                                right: delta,
                            },
                        );
                        let uf = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::GreaterEqual,
                                left: pd,
                                right: modulo,
                            },
                        );
                        let ds = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Add,
                                left: lane,
                                right: delta,
                            },
                        );
                        let fs = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: ds,
                                right: modulo,
                            },
                        );
                        (uf, ds, fs)
                    };
                    let data_lane = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: use_fill,
                            accept: lane,
                            reject: data_src_raw,
                        },
                    );
                    let fill_lane = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: use_fill,
                            accept: fill_src_raw,
                            reject: lane,
                        },
                    );
                    let data_lane_m = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: data_lane,
                            right: c31,
                        },
                    );
                    let fill_lane_m = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: fill_lane,
                            right: c31,
                        },
                    );
                    let data_raw_idx = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: sg_base,
                            right: data_lane_m,
                        },
                    );
                    let fill_raw_idx = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: sg_base,
                            right: fill_lane_m,
                        },
                    );
                    let data_idx = self.emit_sg_emul_clamped_idx(data_raw_idx, local_idx, 32, out);
                    let fill_idx = self.emit_sg_emul_clamped_idx(fill_raw_idx, local_idx, 32, out);
                    let from_data = self.emit_sg_emul_shuffle(data, nty, data_idx, out)?;
                    let from_fill = self.emit_sg_emul_shuffle(fill, nty, fill_idx, out)?;
                    let res = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: use_fill,
                            accept: from_fill,
                            reject: from_data,
                        },
                    );
                    return Ok(Some(res));
                }
                _ => return Ok(None),
            }
        }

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
            if matches!(base, "shuffle_and_fill_up" | "shuffle_and_fill_down") && args.len() >= 4 {
                self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
                let is_up = base == "shuffle_and_fill_up";
                let data = self.eval_value(args[0], out)?;
                let fill = self.eval_value(args[1], out)?;
                let delta = self.eval_value(args[2], out)?;
                let modulo_raw = self.eval_value(args[3], out)?;
                let lane = self.ensure_naga_builtin_arg(AirBuiltin::SubgroupLocalInvocationId)?;
                let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                let modulo = self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Max,
                        arg: modulo_raw,
                        arg1: Some(c1),
                        arg2: None,
                        arg3: None,
                    },
                );
                let pos = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Modulo,
                        left: lane,
                        right: modulo,
                    },
                );
                let (use_fill, data_src_raw, fill_src_raw) = if is_up {
                    let uf = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Less,
                            left: pos,
                            right: delta,
                        },
                    );
                    let ds = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Subtract,
                            left: lane,
                            right: delta,
                        },
                    );
                    let lm = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: lane,
                            right: modulo,
                        },
                    );
                    let fs = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Subtract,
                            left: lm,
                            right: delta,
                        },
                    );
                    (uf, ds, fs)
                } else {
                    let pd = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: pos,
                            right: delta,
                        },
                    );
                    let uf = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::GreaterEqual,
                            left: pd,
                            right: modulo,
                        },
                    );
                    let ds = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: lane,
                            right: delta,
                        },
                    );
                    let fs = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Subtract,
                            left: ds,
                            right: modulo,
                        },
                    );
                    (uf, ds, fs)
                };
                let data_src = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: use_fill,
                        accept: lane,
                        reject: data_src_raw,
                    },
                );
                let fill_src = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: use_fill,
                        accept: fill_src_raw,
                        reject: lane,
                    },
                );
                let from_data =
                    self.add_pre_emit(naga::Expression::SubgroupOperationResult { ty: nty });
                out.push(
                    naga::Statement::SubgroupGather {
                        mode: naga::GatherMode::Shuffle(data_src),
                        argument: data,
                        result: from_data,
                    },
                    naga::Span::UNDEFINED,
                );
                let from_fill =
                    self.add_pre_emit(naga::Expression::SubgroupOperationResult { ty: nty });
                out.push(
                    naga::Statement::SubgroupGather {
                        mode: naga::GatherMode::Shuffle(fill_src),
                        argument: fill,
                        result: from_fill,
                    },
                    naga::Span::UNDEFINED,
                );
                let res = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: use_fill,
                        accept: from_fill,
                        reject: from_data,
                    },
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

    /// Race-free `atomicCompareExchangeWeak` CAS loop for FP32 atomic RMW (`add`/`sub`/`min`/`max`/`xchg`).
    fn emit_atomic_fp32_rmw(
        &mut self,
        pinfo: PtrInfo,
        op: AtomicRmwOp,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let word_ptr = self.word_ptr_expr(pinfo.base, pinfo.offset, out)?;
        if matches!(op, AtomicRmwOp::Xchg) {
            let bits = self.bitcast_kind(val, naga::ScalarKind::Uint, out);
            let old_bits = self.add_pre_emit(naga::Expression::AtomicResult {
                ty: self.ty_u32,
                comparison: false,
            });
            out.push(
                naga::Statement::Atomic {
                    pointer: word_ptr,
                    fun: naga::AtomicFunction::Exchange { compare: None },
                    value: bits,
                    result: Some(old_bits),
                },
                naga::Span::UNDEFINED,
            );
            return Ok(self.bitcast_kind(old_bits, naga::ScalarKind::Float, out));
        }

        let cas_ty = self.module.generate_predeclared_type(
            naga::PredeclaredType::AtomicCompareExchangeWeakResult(naga::Scalar::U32),
        );
        let old_var = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_fatom_old".to_string()),
                ty: self.ty_f32,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        let old_var_ptr = self.add_pre_emit(naga::Expression::LocalVariable(old_var));

        let mut loop_body = naga::Block::new();
        let old_bits = self.emit_expr(&mut loop_body, naga::Expression::Load { pointer: word_ptr });
        let old_f = self.bitcast_kind(old_bits, naga::ScalarKind::Float, &mut loop_body);
        let new_f = match op {
            AtomicRmwOp::Add => self.emit_expr(
                &mut loop_body,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: old_f,
                    right: val,
                },
            ),
            AtomicRmwOp::Sub => self.emit_expr(
                &mut loop_body,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Subtract,
                    left: old_f,
                    right: val,
                },
            ),
            AtomicRmwOp::Min | AtomicRmwOp::UMin => self.emit_expr(
                &mut loop_body,
                naga::Expression::Math {
                    fun: naga::MathFunction::Min,
                    arg: old_f,
                    arg1: Some(val),
                    arg2: None,
                    arg3: None,
                },
            ),
            AtomicRmwOp::Max | AtomicRmwOp::UMax => self.emit_expr(
                &mut loop_body,
                naga::Expression::Math {
                    fun: naga::MathFunction::Max,
                    arg: old_f,
                    arg1: Some(val),
                    arg2: None,
                    arg3: None,
                },
            ),
            _ => {
                return Err(AirError::Lower(format!(
                    "unsupported float atomic RMW op {op:?}"
                )));
            }
        };
        let new_bits = self.bitcast_kind(new_f, naga::ScalarKind::Uint, &mut loop_body);
        let cas_res = self.add_pre_emit(naga::Expression::AtomicResult {
            ty: cas_ty,
            comparison: true,
        });
        loop_body.push(
            naga::Statement::Atomic {
                pointer: word_ptr,
                fun: naga::AtomicFunction::Exchange {
                    compare: Some(old_bits),
                },
                value: new_bits,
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
        brk.push(
            naga::Statement::Store {
                pointer: old_var_ptr,
                value: old_f,
            },
            naga::Span::UNDEFINED,
        );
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
        Ok(self.emit_expr(out, naga::Expression::Load { pointer: old_var_ptr }))
    }

    /// Lower `air.atomic.{global,local}.cmpxchg.{weak,strong}.i32(dst, expected_ptr, desired, ...)`.
    /// Updates `*expected_ptr` with the previous value and returns `1u` on exchange or `0u` otherwise.
    fn emit_atomic_cmpxchg(
        &mut self,
        dst_pinfo: PtrInfo,
        exp_pinfo: PtrInfo,
        desired: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let word_ptr = self.word_ptr_expr(dst_pinfo.base, dst_pinfo.offset, out)?;
        let expected = self.load_u32_word(exp_pinfo.base, exp_pinfo.offset, out)?;
        let cas_ty = self.module.generate_predeclared_type(
            naga::PredeclaredType::AtomicCompareExchangeWeakResult(naga::Scalar::U32),
        );
        let cas_res = self.add_pre_emit(naga::Expression::AtomicResult {
            ty: cas_ty,
            comparison: true,
        });
        out.push(
            naga::Statement::Atomic {
                pointer: word_ptr,
                fun: naga::AtomicFunction::Exchange {
                    compare: Some(expected),
                },
                value: desired,
                result: Some(cas_res),
            },
            naga::Span::UNDEFINED,
        );
        let old_val = self.emit_expr(
            out,
            naga::Expression::AccessIndex {
                base: cas_res,
                index: 0,
            },
        );
        let exchanged = self.emit_expr(
            out,
            naga::Expression::AccessIndex {
                base: cas_res,
                index: 1,
            },
        );
        self.store_u32_word(exp_pinfo.base, exp_pinfo.offset, old_val, out)?;
        let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
        let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
        // Apple AIR `air.atomic.*.cmpxchg.*` returns 0 on exchange success and non-zero on failure.
        Ok(self.emit_expr(
            out,
            naga::Expression::Select {
                condition: exchanged,
                accept: c0,
                reject: c1,
            },
        ))
    }

    /// Race-free signed `i32` atomic min/max over `atomic<u32>` storage using CAS.
    fn emit_atomic_i32_minmax(
        &mut self,
        pinfo: PtrInfo,
        is_max: bool,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let word_ptr = self.word_ptr_expr(pinfo.base, pinfo.offset, out)?;
        let cas_ty = self.module.generate_predeclared_type(
            naga::PredeclaredType::AtomicCompareExchangeWeakResult(naga::Scalar::U32),
        );
        let old_var = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_iatom_old".to_string()),
                ty: self.ty_u32,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        let old_var_ptr = self.add_pre_emit(naga::Expression::LocalVariable(old_var));
        let val_s = self.bitcast_kind(val, naga::ScalarKind::Sint, out);

        let mut loop_body = naga::Block::new();
        let old_u = self.emit_expr(&mut loop_body, naga::Expression::Load { pointer: word_ptr });
        let old_s = self.bitcast_kind(old_u, naga::ScalarKind::Sint, &mut loop_body);
        let next_s = self.emit_expr(
            &mut loop_body,
            naga::Expression::Math {
                fun: if is_max {
                    naga::MathFunction::Max
                } else {
                    naga::MathFunction::Min
                },
                arg: old_s,
                arg1: Some(val_s),
                arg2: None,
                arg3: None,
            },
        );
        let next_u = self.bitcast_kind(next_s, naga::ScalarKind::Uint, &mut loop_body);
        let cas_res = self.add_pre_emit(naga::Expression::AtomicResult {
            ty: cas_ty,
            comparison: true,
        });
        loop_body.push(
            naga::Statement::Atomic {
                pointer: word_ptr,
                fun: naga::AtomicFunction::Exchange {
                    compare: Some(old_u),
                },
                value: next_u,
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
        brk.push(
            naga::Statement::Store {
                pointer: old_var_ptr,
                value: old_u,
            },
            naga::Span::UNDEFINED,
        );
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
        Ok(self.emit_expr(out, naga::Expression::Load { pointer: old_var_ptr }))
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

    pub(crate) fn eval_ptr(&mut self, val_id: ValueId, out: &mut naga::Block) -> Result<PtrInfo, AirError> {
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
                offset: if ppv.word_aligned {
                    ByteOffset::WordDynamic(off)
                } else {
                    ByteOffset::Dynamic(off)
                },
            });
        }
        // Check constant GEP / constant BitCast / null pointer in module or function-local constants.
        if let Ok(air_val) = self.air.resolve_value(self.func, val_id) {
            match air_val.kind.clone() {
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
        // Speculatively hoisted load from a buffer disabled by a false function_constant predicate.
        if pinfo.base == PtrBase::DisabledFc {
            let nty = self.lower_value_type(ty_id)?;
            return Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)));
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
            AirType::BFloat => {
                let u16_val = self.load_u16(pinfo, out)?;
                Ok(self.bf16_u16_to_f32_expr(u16_val, out))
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
                if self.is_simdgroup_mat_type(ty_id) {
                    // Per-lane `vec2<f32>` storage for local simdgroup_matrix allocas (e.g. gated_delta).
                    let w0 = self.load_u32_word(pinfo.base, pinfo.offset, out)?;
                    let f0 = self.bitcast_kind(w0, naga::ScalarKind::Float, out);
                    let p1 = self.add_byte_offset(pinfo, ByteOffset::Const(4), out);
                    let w1 = self.load_u32_word(p1.base, p1.offset, out)?;
                    let f1 = self.bitcast_kind(w1, naga::ScalarKind::Float, out);
                    return Ok(self.emit_expr(
                        out,
                        naga::Expression::Compose {
                            ty: self.ty_vec2_f32,
                            components: vec![f0, f1],
                        },
                    ));
                }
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
        if pinfo.base == PtrBase::DisabledFc {
            return Ok(());
        }
        match self.air.get_type(ty_id)?.clone() {
            AirType::Int(1) => {
                let cond = self.coerce_to_bool_scalar(val, out);
                let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                let b = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: cond,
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
            AirType::BFloat => {
                let bf16_bits = self.f32_to_bf16_u16_expr(val, out);
                self.store_u16(pinfo, bf16_bits, out)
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
                if self.is_simdgroup_mat_type(ty_id) {
                    let f0 = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex { base: val, index: 0 },
                    );
                    let f1 = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex { base: val, index: 1 },
                    );
                    let w0 = self.bitcast_kind(f0, naga::ScalarKind::Uint, out);
                    let w1 = self.bitcast_kind(f1, naga::ScalarKind::Uint, out);
                    self.store_u32_word(pinfo.base, pinfo.offset, w0, out)?;
                    let p1 = self.add_byte_offset(pinfo, ByteOffset::Const(4), out);
                    return self.store_u32_word(p1.base, p1.offset, w1, out);
                }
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
        if let PtrBase::Immediate { global, num_words } = base {
            let base_expr = self.add_pre_emit(naga::Expression::GlobalVariable(global));
            return match offset {
                ByteOffset::Const(c) => {
                    let word_idx = c >> 2;
                    if word_idx >= num_words {
                        return Err(AirError::Lower(format!(
                            "immediate buffer word index {word_idx} out of bounds ({num_words} words)"
                        )));
                    }
                    Ok(self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: base_expr,
                            index: word_idx,
                        },
                    ))
                }
                ByteOffset::WordDynamic(_) | ByteOffset::Dynamic(_) => Err(AirError::Lower(
                    "dynamic indexing into immediate buffer is unsupported".to_string(),
                )),
            };
        }
        let base_expr = match base {
            PtrBase::Storage { global, .. }
            | PtrBase::Workgroup { global, .. }
            | PtrBase::PrivateConst { global } => {
                self.add_pre_emit(naga::Expression::GlobalVariable(global))
            }
            PtrBase::Local { local } => self.add_pre_emit(naga::Expression::LocalVariable(local)),
            PtrBase::Immediate { .. }
            | PtrBase::Texture { .. }
            | PtrBase::Sampler { .. }
            | PtrBase::AccelStruct { .. }
            | PtrBase::RayQuery { .. }
            | PtrBase::FuncConst(_)
            | PtrBase::DisabledFc
            | PtrBase::Null => {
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
            } | PtrBase::Immediate { .. }
                | PtrBase::PrivateConst { .. }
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
            } | PtrBase::Immediate { .. }
                | PtrBase::PrivateConst { .. }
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
            // Wait-free atomic bitfield update (`atomicAnd` + `atomicOr`) for sub-word stores
            // into Storage/Workgroup memory. Disjoint sub-word lanes within the same 32-bit word
            // touch non-overlapping bit masks, so clearing the target lane and ORing the new bits
            // commutes across concurrent threads without a CAS spinloop (and avoids Safari/WebKit
            // macOS 27.2's broken `atomicCompareExchangeWeak` MSL codegen).
            let word_ptr = self.word_ptr_expr(pinfo.base, aligned_off, out)?;
            out.push(
                naga::Statement::Atomic {
                    pointer: word_ptr,
                    fun: naga::AtomicFunction::And,
                    value: inv_mask,
                    result: None,
                },
                naga::Span::UNDEFINED,
            );
            out.push(
                naga::Statement::Atomic {
                    pointer: word_ptr,
                    fun: naga::AtomicFunction::InclusiveOr,
                    value: placed,
                    result: None,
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
        let mask = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(U8_MASK)));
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
        self.store_subword_masked(pinfo, val, U8_MASK, 3, out)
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
        let mask = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(U16_MASK)));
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
        self.store_subword_masked(pinfo, val, U16_MASK, 2, out)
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
        let is_float_load = matches!(
            self.air.get_type(load_ty)?,
            AirType::Float | AirType::Half | AirType::Double | AirType::BFloat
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
                    if is_bool_load {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(f != 0.0)))
                    } else if is_float_load {
                        self.emit_f32_lit(f, out)
                    } else {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                            f.to_bits(),
                        )))
                    }
                }
                FunctionConstantValue::U64(u) => {
                    if is_bool_load {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(u != 0)))
                    } else if is_float_load {
                        self.emit_f32_lit(u as f32, out)
                    } else {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(u as u32)))
                    }
                }
                FunctionConstantValue::I64(i) => {
                    if is_bool_load {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(i != 0)))
                    } else if is_float_load {
                        self.emit_f32_lit(i as f32, out)
                    } else {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(i as u32)))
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
            let ov_is_f32 = ov_ty == self.ty_f32;
            if ov_is_bool && !is_bool_load && !is_float_load {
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
            if !ov_is_bool && is_bool_load {
                let zero = if ov_is_f32 {
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)))
                } else {
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)))
                };
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::NotEqual,
                        left: ov_expr,
                        right: zero,
                    },
                ));
            }
            return Ok(ov_expr);
        }

        // Default zero value for unspecified function constant.
        let nty = self.lower_value_type(load_ty)?;
        Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)))
    }

    fn naga_type_scalar_shape(
        &self,
        ty: naga::Handle<naga::Type>,
    ) -> Option<(Option<naga::VectorSize>, naga::Scalar)> {
        match self.module.types[ty].inner {
            naga::TypeInner::Scalar(s) => Some((None, s)),
            naga::TypeInner::Vector { size, scalar } => Some((Some(size), scalar)),
            _ => None,
        }
    }

    fn ptr_pointee_naga_type(
        &self,
        ptr: naga::Handle<naga::Expression>,
        depth: u32,
    ) -> Option<naga::Handle<naga::Type>> {
        if depth > 32 {
            return None;
        }
        match self.naga_fn.expressions[ptr] {
            naga::Expression::LocalVariable(lv) => Some(self.naga_fn.local_variables[lv].ty),
            naga::Expression::GlobalVariable(gv) => Some(self.module.global_variables[gv].ty),
            naga::Expression::Access { base, .. } => {
                let bty = self.ptr_pointee_naga_type(base, depth + 1)?;
                match self.module.types[bty].inner {
                    naga::TypeInner::Array { base: elem, .. } => Some(elem),
                    _ => None,
                }
            }
            naga::Expression::AccessIndex { base, index } => {
                let bty = self.ptr_pointee_naga_type(base, depth + 1)?;
                match &self.module.types[bty].inner {
                    naga::TypeInner::Array { base: elem, .. } => Some(*elem),
                    naga::TypeInner::Struct { members, .. } => {
                        members.get(index as usize).map(|m| m.ty)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn expr_naga_type(
        &self,
        h: naga::Handle<naga::Expression>,
        depth: u32,
    ) -> Option<naga::Handle<naga::Type>> {
        if depth > 32 {
            return None;
        }
        match self.naga_fn.expressions[h] {
            naga::Expression::ZeroValue(ty)
            | naga::Expression::Compose { ty, .. }
            | naga::Expression::Bitcast { ty, .. }
            | naga::Expression::SubgroupOperationResult { ty }
            | naga::Expression::AtomicResult { ty, .. } => Some(ty),
            naga::Expression::Constant(c) => Some(self.module.constants[c].ty),
            naga::Expression::Override(o) => Some(self.module.overrides[o].ty),
            naga::Expression::FunctionArgument(idx) => {
                self.naga_fn.arguments.get(idx as usize).map(|a| a.ty)
            }
            naga::Expression::Load { pointer } => self.ptr_pointee_naga_type(pointer, depth + 1),
            naga::Expression::Select { accept, .. } => self.expr_naga_type(accept, depth + 1),
            naga::Expression::Access { base, .. } => {
                let bty = self.expr_naga_type(base, depth + 1)?;
                match self.module.types[bty].inner {
                    naga::TypeInner::Array { base: elem, .. } => Some(elem),
                    _ => None,
                }
            }
            naga::Expression::AccessIndex { base, index } => {
                let bty = self.expr_naga_type(base, depth + 1)?;
                match &self.module.types[bty].inner {
                    naga::TypeInner::Array { base: elem, .. } => Some(*elem),
                    naga::TypeInner::Struct { members, .. } => {
                        members.get(index as usize).map(|m| m.ty)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn expr_scalar_shape(
        &self,
        h: naga::Handle<naga::Expression>,
        depth: u32,
    ) -> Option<(Option<naga::VectorSize>, naga::Scalar)> {
        if depth > 32 {
            return None;
        }
        match self.naga_fn.expressions[h] {
            naga::Expression::Literal(lit) => match lit {
                naga::Literal::Bool(_) => Some((None, naga::Scalar::BOOL)),
                naga::Literal::U32(_) => Some((None, naga::Scalar::U32)),
                naga::Literal::I32(_) => Some((None, naga::Scalar::I32)),
                naga::Literal::F32(_) => Some((None, naga::Scalar::F32)),
                naga::Literal::F64(_) => Some((None, naga::Scalar::F64)),
                naga::Literal::F16(_) => Some((None, naga::Scalar::F16)),
                naga::Literal::I64(_) => Some((None, naga::Scalar::I64)),
                naga::Literal::U64(_) => Some((None, naga::Scalar::U64)),
                naga::Literal::I16(_) => Some((
                    None,
                    naga::Scalar {
                        kind: naga::ScalarKind::Sint,
                        width: 2,
                    },
                )),
                naga::Literal::U16(_) => Some((
                    None,
                    naga::Scalar {
                        kind: naga::ScalarKind::Uint,
                        width: 2,
                    },
                )),
                naga::Literal::AbstractInt(_) | naga::Literal::AbstractFloat(_) => None,
            },
            naga::Expression::ZeroValue(ty)
            | naga::Expression::Compose { ty, .. }
            | naga::Expression::SubgroupOperationResult { ty }
            | naga::Expression::AtomicResult { ty, .. } => self.naga_type_scalar_shape(ty),
            naga::Expression::Constant(c) => {
                self.naga_type_scalar_shape(self.module.constants[c].ty)
            }
            naga::Expression::Override(o) => {
                self.naga_type_scalar_shape(self.module.overrides[o].ty)
            }
            naga::Expression::FunctionArgument(idx) => {
                let arg = self.naga_fn.arguments.get(idx as usize)?;
                self.naga_type_scalar_shape(arg.ty)
            }
            naga::Expression::Splat { size, value } => {
                let (_, scalar) = self.expr_scalar_shape(value, depth + 1)?;
                Some((Some(size), scalar))
            }
            naga::Expression::Swizzle { size, vector, .. } => {
                let (_, scalar) = self.expr_scalar_shape(vector, depth + 1)?;
                Some((Some(size), scalar))
            }
            naga::Expression::Binary { op, left, .. } => {
                let (vsize, scalar) = self.expr_scalar_shape(left, depth + 1)?;
                match op {
                    naga::BinaryOperator::Equal
                    | naga::BinaryOperator::NotEqual
                    | naga::BinaryOperator::Less
                    | naga::BinaryOperator::LessEqual
                    | naga::BinaryOperator::Greater
                    | naga::BinaryOperator::GreaterEqual
                    | naga::BinaryOperator::LogicalAnd
                    | naga::BinaryOperator::LogicalOr => Some((vsize, naga::Scalar::BOOL)),
                    _ => Some((vsize, scalar)),
                }
            }
            naga::Expression::Unary { op, expr } => {
                let (vsize, scalar) = self.expr_scalar_shape(expr, depth + 1)?;
                match op {
                    naga::UnaryOperator::LogicalNot => Some((vsize, naga::Scalar::BOOL)),
                    _ => Some((vsize, scalar)),
                }
            }
            naga::Expression::Relational { fun, argument } => match fun {
                naga::RelationalFunction::All | naga::RelationalFunction::Any => {
                    Some((None, naga::Scalar::BOOL))
                }
                naga::RelationalFunction::IsNan | naga::RelationalFunction::IsInf => {
                    let (vsize, _) = self.expr_scalar_shape(argument, depth + 1)?;
                    Some((vsize, naga::Scalar::BOOL))
                }
            },
            naga::Expression::Select { accept, .. } => self.expr_scalar_shape(accept, depth + 1),
            naga::Expression::As { expr, target } => {
                let (vsize, _) = self.expr_scalar_shape(expr, depth + 1)?;
                Some((vsize, target))
            }
            naga::Expression::Bitcast { ty, .. } => self.naga_type_scalar_shape(ty),
            naga::Expression::ImageSample {
                image, depth_ref, ..
            } => {
                if depth_ref.is_some() {
                    return Some((None, naga::Scalar::F32));
                }
                let ty = self.ptr_pointee_naga_type(image, depth + 1)?;
                match self.module.types[ty].inner {
                    naga::TypeInner::Image { class, .. } => match class {
                        naga::ImageClass::Depth { .. } => Some((None, naga::Scalar::F32)),
                        naga::ImageClass::Sampled { kind, .. } => {
                            Some((Some(naga::VectorSize::Quad), naga::Scalar { kind, width: 4 }))
                        }
                        naga::ImageClass::Storage { format, .. } => {
                            Some((Some(naga::VectorSize::Quad), format.into()))
                        }
                        naga::ImageClass::External => {
                            Some((Some(naga::VectorSize::Quad), naga::Scalar::F32))
                        }
                    },
                    _ => None,
                }
            }
            naga::Expression::ImageLoad { image, .. } => {
                let ty = self.ptr_pointee_naga_type(image, depth + 1)?;
                match self.module.types[ty].inner {
                    naga::TypeInner::Image { class, .. } => match class {
                        naga::ImageClass::Depth { .. } => Some((None, naga::Scalar::F32)),
                        naga::ImageClass::Sampled { kind, .. } => {
                            Some((Some(naga::VectorSize::Quad), naga::Scalar { kind, width: 4 }))
                        }
                        naga::ImageClass::Storage { format, .. } => {
                            Some((Some(naga::VectorSize::Quad), format.into()))
                        }
                        naga::ImageClass::External => {
                            Some((Some(naga::VectorSize::Quad), naga::Scalar::F32))
                        }
                    },
                    _ => None,
                }
            }
            naga::Expression::Load { pointer } => {
                let ty = self.ptr_pointee_naga_type(pointer, depth + 1)?;
                self.naga_type_scalar_shape(ty)
            }
            naga::Expression::AccessIndex { base, index } => {
                if let Some((Some(_), scalar)) = self.expr_scalar_shape(base, depth + 1) {
                    return Some((None, scalar));
                }
                let ty = self.expr_naga_type(base, depth + 1)?;
                match &self.module.types[ty].inner {
                    naga::TypeInner::Vector { scalar, .. } => Some((None, *scalar)),
                    naga::TypeInner::Array { base: elem, .. } => {
                        self.naga_type_scalar_shape(*elem)
                    }
                    naga::TypeInner::Struct { members, .. } => {
                        let m = members.get(index as usize)?;
                        self.naga_type_scalar_shape(m.ty)
                    }
                    _ => None,
                }
            }
            naga::Expression::Access { base, .. } => {
                if let Some((Some(_), scalar)) = self.expr_scalar_shape(base, depth + 1) {
                    return Some((None, scalar));
                }
                let ty = self.expr_naga_type(base, depth + 1)?;
                match &self.module.types[ty].inner {
                    naga::TypeInner::Vector { scalar, .. } => Some((None, *scalar)),
                    naga::TypeInner::Array { base: elem, .. } => {
                        self.naga_type_scalar_shape(*elem)
                    }
                    _ => None,
                }
            }
            naga::Expression::Derivative { expr, .. } => self.expr_scalar_shape(expr, depth + 1),
            naga::Expression::ImageQuery { image, query } => match query {
                naga::ImageQuery::NumLevels
                | naga::ImageQuery::NumLayers
                | naga::ImageQuery::NumSamples => Some((None, naga::Scalar::U32)),
                naga::ImageQuery::Size { .. } => {
                    let ty = self.ptr_pointee_naga_type(image, depth + 1)?;
                    match self.module.types[ty].inner {
                        naga::TypeInner::Image { dim, .. } => match dim {
                            naga::ImageDimension::D1 => Some((None, naga::Scalar::U32)),
                            naga::ImageDimension::D2 | naga::ImageDimension::Cube => {
                                Some((Some(naga::VectorSize::Bi), naga::Scalar::U32))
                            }
                            naga::ImageDimension::D3 => {
                                Some((Some(naga::VectorSize::Tri), naga::Scalar::U32))
                            }
                        },
                        _ => None,
                    }
                }
            },
            naga::Expression::SubgroupBallotResult => {
                Some((Some(naga::VectorSize::Quad), naga::Scalar::U32))
            }
            naga::Expression::Math { fun, arg, .. } => match fun {
                naga::MathFunction::Dot => {
                    let (_, scalar) = self.expr_scalar_shape(arg, depth + 1)?;
                    Some((None, scalar))
                }
                naga::MathFunction::Pack4x8snorm
                | naga::MathFunction::Pack4x8unorm
                | naga::MathFunction::Pack2x16snorm
                | naga::MathFunction::Pack2x16unorm
                | naga::MathFunction::Pack2x16float
                | naga::MathFunction::Pack4xI8
                | naga::MathFunction::Pack4xU8 => Some((None, naga::Scalar::U32)),
                naga::MathFunction::Unpack4x8snorm | naga::MathFunction::Unpack4x8unorm => {
                    Some((Some(naga::VectorSize::Quad), naga::Scalar::F32))
                }
                naga::MathFunction::Unpack2x16snorm
                | naga::MathFunction::Unpack2x16unorm
                | naga::MathFunction::Unpack2x16float => {
                    Some((Some(naga::VectorSize::Bi), naga::Scalar::F32))
                }
                naga::MathFunction::Unpack4xI8 => {
                    Some((Some(naga::VectorSize::Quad), naga::Scalar::I32))
                }
                naga::MathFunction::Unpack4xU8 => {
                    Some((Some(naga::VectorSize::Quad), naga::Scalar::U32))
                }
                _ => self.expr_scalar_shape(arg, depth + 1),
            },
            _ => None,
        }
    }

    /// Coerce a Naga scalar or vector expression to `bool` / `vecN<bool>` if not already boolean.
    pub(crate) fn coerce_to_bool_like(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let Some((vsize, scalar)) = self.expr_scalar_shape(expr, 0) else {
            return expr;
        };
        if scalar.kind == naga::ScalarKind::Bool {
            return expr;
        }
        let zero_lit = match scalar.kind {
            naga::ScalarKind::Uint => naga::Literal::U32(0),
            naga::ScalarKind::Sint => naga::Literal::I32(0),
            naga::ScalarKind::Float => naga::Literal::F32(0.0),
            _ => return expr,
        };
        let z_scalar = self.add_pre_emit(naga::Expression::Literal(zero_lit));
        let zero = if let Some(size) = vsize {
            self.emit_expr(
                out,
                naga::Expression::Splat {
                    size,
                    value: z_scalar,
                },
            )
        } else {
            z_scalar
        };
        self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::NotEqual,
                left: expr,
                right: zero,
            },
        )
    }

    /// Coerce a Naga expression to scalar `bool` (suitable for `Statement::If` / `BreakIf`).
    fn coerce_to_bool_scalar(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let b = self.coerce_to_bool_like(expr, out);
        if let Some((Some(_), _)) = self.expr_scalar_shape(b, 0) {
            self.emit_expr(
                out,
                naga::Expression::Relational {
                    fun: naga::RelationalFunction::Any,
                    argument: b,
                },
            )
        } else {
            b
        }
    }

    fn eval_bool(
        &mut self,
        val_id: ValueId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let v = self.eval_value(val_id, out)?;
        if let Some((vsize, scalar)) = self.expr_scalar_shape(v, 0) {
            if vsize.is_none() && scalar.kind == naga::ScalarKind::Bool {
                return Ok(v);
            }
            return Ok(self.coerce_to_bool_scalar(v, out));
        }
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

    pub(crate) fn eval_value(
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
            if !self.in_state_machine && self.active_pred.is_none() {
                if let Some(&lit) = self.const_spill_vals.get(&lv) {
                    return Ok(self.add_pre_emit(naga::Expression::Literal(lit)));
                }
            }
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

    fn splat_const_scalar(
        &mut self,
        vec_ty_id: TypeId,
        scalar: naga::Handle<naga::Expression>,
        len: u32,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let Ok(vs) = to_vec_size(len) {
            Ok(self.emit_expr(
                out,
                naga::Expression::Splat {
                    size: vs,
                    value: scalar,
                },
            ))
        } else {
            let nty = self.lower_value_type(vec_ty_id)?;
            let comps = vec![scalar; len as usize];
            Ok(self.emit_expr(
                out,
                naga::Expression::Compose {
                    ty: nty,
                    components: comps,
                },
            ))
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
            AirConst::Int(n) => {
                let (scalar_ty, vec_len) = match self.air.get_type(ty_id)? {
                    AirType::Vector { elem, len } => (*elem, Some(*len)),
                    _ => (ty_id, None),
                };
                let scalar = match self.air.get_type(scalar_ty)? {
                    AirType::Int(1) => self.add_pre_emit(naga::Expression::Literal(
                        naga::Literal::Bool((*n & 1) != 0),
                    )),
                    AirType::Int(bits) if *bits > 1 && *bits < 32 => {
                        let mask = (1u64 << *bits) - 1;
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                            (*n & mask) as u32,
                        )))
                    }
                    _ => self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        *n as u32,
                    ))),
                };
                if let Some(len) = vec_len {
                    self.splat_const_scalar(ty_id, scalar, len, out)
                } else {
                    Ok(scalar)
                }
            }
            AirConst::Float16(bits) => {
                let f = f16_bits_to_f32(*bits);
                let scalar = self.emit_f32_lit(f, out);
                if let AirType::Vector { len, .. } = self.air.get_type(ty_id)?.clone() {
                    self.splat_const_scalar(ty_id, scalar, len, out)
                } else {
                    Ok(scalar)
                }
            }
            AirConst::BFloat16(bits) => {
                let f = f32::from_bits((*bits as u32) << 16);
                let scalar = self.emit_f32_lit(f, out);
                if let AirType::Vector { len, .. } = self.air.get_type(ty_id)?.clone() {
                    self.splat_const_scalar(ty_id, scalar, len, out)
                } else {
                    Ok(scalar)
                }
            }
            AirConst::Float32(f) => {
                let scalar = self.emit_f32_lit(*f, out);
                if let AirType::Vector { len, .. } = self.air.get_type(ty_id)?.clone() {
                    self.splat_const_scalar(ty_id, scalar, len, out)
                } else {
                    Ok(scalar)
                }
            }
            AirConst::Float64(f) => {
                let scalar = self.emit_f32_lit(*f as f32, out);
                if let AirType::Vector { len, .. } = self.air.get_type(ty_id)?.clone() {
                    self.splat_const_scalar(ty_id, scalar, len, out)
                } else {
                    Ok(scalar)
                }
            }
            AirConst::Data(items) => {
                let (elem_ty, raw_count) = match self.air.get_type(ty_id)? {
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
                let count = if self.is_simdgroup_mat_type(ty_id) {
                    2
                } else {
                    raw_count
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
                        AirType::BFloat => self.emit_f32_lit(f32::from_bits((raw as u32) << 16), out),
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
                let eff_items = if self.is_simdgroup_mat_type(ty_id) {
                    &items[..items.len().min(2)]
                } else {
                    items.as_slice()
                };
                if eff_items.len() > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "constant aggregate item count {} exceeds {MAX_UNROLLED_AGG_ELEMS}",
                        eff_items.len()
                    )));
                }
                let nty = self.lower_value_type(ty_id)?;
                if eff_items.is_empty() {
                    return Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)));
                }
                let mut comps = Vec::with_capacity(eff_items.len());
                for &item_id in eff_items {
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
                        if self.int_elem_bits(ty_id) == Some(1) {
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
                        if self.int_elem_bits(src_ty) == Some(1) {
                            let cond = self.coerce_to_bool_like(src, out);
                            let one = self.splat_u32_like(ty_id, 1, out)?;
                            let zero = self.splat_u32_like(ty_id, 0, out)?;
                            Ok(self.emit_expr(
                                out,
                                naga::Expression::Select {
                                    condition: cond,
                                    accept: one,
                                    reject: zero,
                                },
                            ))
                        } else {
                            self.mask_narrow_uint(src, src_ty, out)
                        }
                    }
                    CastOp::SExt => {
                        if self.int_elem_bits(src_ty) == Some(1) {
                            let cond = self.coerce_to_bool_like(src, out);
                            let neg1 = self.splat_u32_like(ty_id, u32::MAX, out)?;
                            let zero = self.splat_u32_like(ty_id, 0, out)?;
                            let v = self.emit_expr(
                                out,
                                naga::Expression::Select {
                                    condition: cond,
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
                                target: naga::Scalar::U32,
                            },
                        );
                        if self.int_elem_bits(ty_id) == Some(1) {
                            let one = self.splat_u32_like(ty_id, 1, out)?;
                            let zero = self.splat_u32_like(ty_id, 0, out)?;
                            let bit = self.emit_expr(
                                out,
                                naga::Expression::Binary {
                                    op: naga::BinaryOperator::And,
                                    left: u,
                                    right: one,
                                },
                            );
                            Ok(self.emit_expr(
                                out,
                                naga::Expression::Binary {
                                    op: naga::BinaryOperator::NotEqual,
                                    left: bit,
                                    right: zero,
                                },
                            ))
                        } else {
                            self.mask_narrow_uint(u, ty_id, out)
                        }
                    }
                    CastOp::FpToSi => {
                        let s = self.emit_expr(
                            out,
                            naga::Expression::As {
                                expr: src,
                                target: naga::Scalar::I32,
                            },
                        );
                        let u = self.bitcast_kind(s, naga::ScalarKind::Uint, out);
                        if self.int_elem_bits(ty_id) == Some(1) {
                            let one = self.splat_u32_like(ty_id, 1, out)?;
                            let zero = self.splat_u32_like(ty_id, 0, out)?;
                            let bit = self.emit_expr(
                                out,
                                naga::Expression::Binary {
                                    op: naga::BinaryOperator::And,
                                    left: u,
                                    right: one,
                                },
                            );
                            Ok(self.emit_expr(
                                out,
                                naga::Expression::Binary {
                                    op: naga::BinaryOperator::NotEqual,
                                    left: bit,
                                    right: zero,
                                },
                            ))
                        } else {
                            self.mask_narrow_uint(u, ty_id, out)
                        }
                    }
                    CastOp::UiToFp => {
                        let u = if self.int_elem_bits(src_ty) == Some(1) {
                            let cond = self.coerce_to_bool_like(src, out);
                            let one = self.splat_u32_like(src_ty, 1, out)?;
                            let zero = self.splat_u32_like(src_ty, 0, out)?;
                            self.emit_expr(
                                out,
                                naga::Expression::Select {
                                    condition: cond,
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
                                target: naga::Scalar::F32,
                            },
                        ))
                    }
                    CastOp::SiToFp => {
                        if self.int_elem_bits(src_ty) == Some(1) {
                            let cond = self.coerce_to_bool_like(src, out);
                            let neg1 = self.splat_f32_like(ty_id, -1.0, out)?;
                            let zero = self.splat_f32_like(ty_id, 0.0, out)?;
                            Ok(self.emit_expr(
                                out,
                                naga::Expression::Select {
                                    condition: cond,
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
                                    target: naga::Scalar::F32,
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
            let cond = self.coerce_to_bool_scalar(raw, out);
            let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
            let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
            Ok(self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: cond,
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

    pub(crate) fn lower_value_type(&mut self, ty_id: TypeId) -> Result<naga::Handle<naga::Type>, AirError> {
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
                    if self.has_simdgroup_matrix
                        && len == 64
                        && matches!(
                            self.air.get_type(elem),
                            Ok(AirType::Float | AirType::Half | AirType::BFloat)
                        )
                    {
                        return Ok(self.ty_vec2_f32);
                    }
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
                    if len32 > MAX_ARRAY_LEN {
                        return Err(AirError::Lower(format!(
                            "array length {len32} exceeds maximum {MAX_ARRAY_LEN}"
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

    pub(crate) fn naga_type_size_align(&mut self, ty: naga::Handle<naga::Type>) -> (u32, u32) {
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

    fn splat_f32_like(
        &mut self,
        ty_id: TypeId,
        val: f32,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let lit = self.emit_f32_lit(val, out);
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

    /// Convert a low-16-bit IEEE bfloat16 pattern in a `u32` into an `f32` expression.
    fn bf16_u16_to_f32_expr(
        &mut self,
        u16_val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let c16 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(16)));
        let shifted = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftLeft,
                left: u16_val,
                right: c16,
            },
        );
        self.bitcast_kind(shifted, naga::ScalarKind::Float, out)
    }

    /// Convert an `f32` expression into a round-to-nearest-even IEEE bfloat16 pattern in `u32` (`0..=0xFFFF`).
    fn f32_to_bf16_u16_expr(
        &mut self,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let bits = self.bitcast_kind(val, naga::ScalarKind::Uint, out);
        let c16 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(16)));
        let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
        let c_7fff =
            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(BF16_ROUND_BIAS)));
        let c_abs_mask =
            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(F32_ABS_MASK)));
        let c_inf =
            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(F32_EXP_MASK)));
        let c_qnan =
            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(BF16_QNAN_BITS)));
        let hi = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: bits,
                right: c16,
            },
        );
        let lsb = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: hi,
                right: c1,
            },
        );
        let bias = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: c_7fff,
                right: lsb,
            },
        );
        let rounded_bits = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: bits,
                right: bias,
            },
        );
        let rounded = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: rounded_bits,
                right: c16,
            },
        );
        let abs_bits = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: bits,
                right: c_abs_mask,
            },
        );
        let is_nan = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Greater,
                left: abs_bits,
                right: c_inf,
            },
        );
        self.emit_expr(
            out,
            naga::Expression::Select {
                condition: is_nan,
                accept: c_qnan,
                reject: rounded,
            },
        )
    }

    pub(crate) fn splat_u32_like(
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

    pub(crate) fn bitcast_kind(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        kind: naga::ScalarKind,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let (vsize, width) = match self.expr_scalar_shape(expr, 0) {
            Some((vs, s)) => (vs, s.width),
            None => (None, 4),
        };
        let scalar = naga::Scalar { kind, width };
        let inner = match vsize {
            Some(size) => naga::TypeInner::Vector { size, scalar },
            None => naga::TypeInner::Scalar(scalar),
        };
        let ty = add_type(&mut self.module, inner, None);
        self.emit_expr(out, naga::Expression::Bitcast { expr, ty })
    }

    fn load_u32_packed_bytes(
        &mut self,
        pinfo: PtrInfo,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let mut acc = self.load_u8(pinfo, out)?;
        for bi in 1..4u32 {
            let bp = self.add_byte_offset(pinfo, ByteOffset::Const(bi), out);
            let b = self.load_u8(bp, out)?;
            let sh = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(bi * 8)));
            let shifted = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::ShiftLeft,
                    left: b,
                    right: sh,
                },
            );
            acc = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::InclusiveOr,
                    left: acc,
                    right: shifted,
                },
            );
        }
        Ok(acc)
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

    fn offset_to_word_u32_expr(
        &mut self,
        offset: ByteOffset,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        match offset {
            ByteOffset::Const(c) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(c >> 2)))
            }
            ByteOffset::WordDynamic(w) => w,
            ByteOffset::Dynamic(h) => {
                let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: h,
                        right: c2,
                    },
                )
            }
        }
    }

    pub(crate) fn const_u32(&self, val_id: ValueId) -> Option<u32> {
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

    pub(crate) fn callee_name(&self, val_id: ValueId) -> Option<&str> {
        let v = self.air.resolve_value(self.func, val_id).ok()?;
        match v.kind {
            AirValueKind::Function(idx) => Some(self.air.functions[idx].name.as_str()),
            _ => None,
        }
    }

    // -----------------------------------------------------------------------
    // Expression arena & lexical scope management
    // -----------------------------------------------------------------------

    pub(crate) fn add_pre_emit(&mut self, expr: naga::Expression) -> naga::Handle<naga::Expression> {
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

    fn try_extract_scalar_const_lit(&self, h: naga::Handle<naga::Expression>) -> Option<naga::Literal> {
        match self.naga_fn.expressions[h] {
            naga::Expression::Literal(lit @ (naga::Literal::U32(_) | naga::Literal::Bool(_))) => {
                Some(lit)
            }
            naga::Expression::ZeroValue(ty) if ty == self.ty_u32 => Some(naga::Literal::U32(0)),
            naga::Expression::ZeroValue(ty) if ty == self.ty_bool => {
                Some(naga::Literal::Bool(false))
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

    pub(crate) fn emit_expr(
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
                    let is_strict_u32_pair = matches!(
                        (&self.naga_fn.expressions[left], &self.naga_fn.expressions[right]),
                        (
                            naga::Expression::Literal(naga::Literal::U32(_)),
                            naga::Expression::Literal(naga::Literal::U32(_))
                        )
                    ) || (matches!(
                        self.naga_fn.expressions[left],
                        naga::Expression::Literal(naga::Literal::U32(_))
                    ) && matches!(
                        self.naga_fn.expressions[right],
                        naga::Expression::ZeroValue(ty) if ty == self.ty_u32
                    )) || (matches!(
                        self.naga_fn.expressions[left],
                        naga::Expression::ZeroValue(ty) if ty == self.ty_u32
                    ) && matches!(
                        self.naga_fn.expressions[right],
                        naga::Expression::Literal(naga::Literal::U32(_))
                    ));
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
                            naga::BinaryOperator::Less if is_strict_u32_pair => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::Bool(a < b),
                                ));
                            }
                            naga::BinaryOperator::LessEqual if is_strict_u32_pair => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::Bool(a <= b),
                                ));
                            }
                            naga::BinaryOperator::Greater if is_strict_u32_pair => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::Bool(a > b),
                                ));
                            }
                            naga::BinaryOperator::GreaterEqual if is_strict_u32_pair => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::Bool(a >= b),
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
                } else {
                    // Single-sided boolean absorption (dead-code eliminates combined FC guards!).
                    let lb = self.try_eval_const_bool_expr(left);
                    let rb = self.try_eval_const_bool_expr(right);
                    match (op, lb, rb) {
                        (
                            naga::BinaryOperator::LogicalAnd | naga::BinaryOperator::And,
                            Some(false),
                            _,
                        )
                        | (
                            naga::BinaryOperator::LogicalAnd | naga::BinaryOperator::And,
                            _,
                            Some(false),
                        ) => {
                            return self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::Bool(false),
                            ));
                        }
                        (
                            naga::BinaryOperator::LogicalAnd | naga::BinaryOperator::And,
                            Some(true),
                            _,
                        ) => return right,
                        (
                            naga::BinaryOperator::LogicalAnd | naga::BinaryOperator::And,
                            _,
                            Some(true),
                        ) => return left,
                        (
                            naga::BinaryOperator::LogicalOr | naga::BinaryOperator::InclusiveOr,
                            Some(true),
                            _,
                        )
                        | (
                            naga::BinaryOperator::LogicalOr | naga::BinaryOperator::InclusiveOr,
                            _,
                            Some(true),
                        ) => {
                            return self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::Bool(true),
                            ));
                        }
                        (
                            naga::BinaryOperator::LogicalOr | naga::BinaryOperator::InclusiveOr,
                            Some(false),
                            _,
                        ) => return right,
                        (
                            naga::BinaryOperator::LogicalOr | naga::BinaryOperator::InclusiveOr,
                            _,
                            Some(false),
                        ) => return left,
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
                if let (Some(a), Some(r)) = (
                    self.try_eval_const_bool_expr(accept),
                    self.try_eval_const_bool_expr(reject),
                ) {
                    if a == r {
                        return self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(a)));
                    }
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

    pub(crate) fn bind_val(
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
            if !self.in_state_machine && self.active_pred.is_none() {
                if let Some(lit) = self.try_extract_scalar_const_lit(expr) {
                    self.const_spill_vals.insert(lv, lit);
                } else {
                    self.const_spill_vals.remove(&lv);
                }
            } else {
                self.const_spill_vals.remove(&lv);
            }
        }
    }

    pub(crate) fn bind_ptr(&mut self, vid: ValueId, pinfo: PtrInfo, out: &mut naga::Block) {
        if let Some(top) = self.ptr_scope_stack.last_mut() {
            top.insert(vid, pinfo);
        }
        if let Some(&ppv) = self.ptr_phi_vars.get(&vid) {
            let off = if ppv.word_aligned {
                self.offset_to_word_u32_expr(pinfo.offset, out)
            } else {
                self.offset_to_u32_expr(pinfo.offset, out)
            };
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

pub(crate) fn add_type(
    module: &mut naga::Module,
    inner: naga::TypeInner,
    name: Option<String>,
) -> naga::Handle<naga::Type> {
    module
        .types
        .insert(naga::Type { name, inner }, naga::Span::UNDEFINED)
}

pub(crate) fn to_vec_size(len: u32) -> Result<naga::VectorSize, AirError> {
    match len {
        2 => Ok(naga::VectorSize::Bi),
        3 => Ok(naga::VectorSize::Tri),
        4 => Ok(naga::VectorSize::Quad),
        _ => Err(AirError::Lower(format!("unsupported vector length {len}"))),
    }
}

pub(crate) fn sanitize_ident(name: &str) -> String {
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
    let exp = u32::from((bits >> 10) & F16_EXP_MASK);
    let frac = u32::from(bits & F16_FRAC_MASK);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal half -> normal f32.
            let mut m = frac;
            let mut e = F32_EXP_BIAS - F16_SUBNORM_BIAS;
            while (m & F16_IMP_BIT) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= u32::from(F16_FRAC_MASK);
            sign | ((e as u32) << F32_EXP_SHIFT) | (m << F16_TO_F32_FRAC)
        }
    } else if exp == F16_EXP_MAX {
        sign | (F32_EXP_ALL1 << F32_EXP_SHIFT) | (frac << F16_TO_F32_FRAC)
    } else {
        sign | ((exp + F16_TO_F32_EXP) << F32_EXP_SHIFT) | (frac << F16_TO_F32_FRAC)
    };
    f32::from_bits(f32_bits)
}

pub(crate) fn for_each_inst_operand(inst: &AirInst, f: &mut impl FnMut(ValueId)) {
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

    fn assert_valid_wgsl_and_spirv(
        lowered: &LoweredKernel,
        #[allow(unused_variables)] expected_stage: naga::ShaderStage,
        #[allow(unused_variables)] expected_entry: &str,
    ) -> String {
        let wgsl = crate::to_wgsl(lowered).expect("WGSL emission should succeed");
        assert!(!wgsl.is_empty());

        #[cfg(not(target_arch = "wasm32"))]
        {
            let words = crate::to_spirv(lowered).expect("Vulkan 1.3 SPIR-V emission should succeed");
            assert!(words.len() > 16, "SPIR-V binary too small");
            assert_eq!(words[0], 0x0723_0203, "invalid SPIR-V magic word");
            assert!(
                words[1] >= 0x0001_0500,
                "expected SPIR-V >= 1.5 for Vulkan 1.3, got 0x{:08x}",
                words[1]
            );
            let mut bytes = Vec::with_capacity(words.len() * 4);
            for &w in &words {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            let spv_in_opts = naga::front::spv::Options {
                adjust_coordinate_space: false,
                strict_capabilities: false,
                block_ctx_dump_prefix: None,
            };
            let parsed = naga::front::spv::parse_u8_slice(&bytes, &spv_in_opts)
                .unwrap_or_else(|e| panic!("naga::front::spv failed for '{expected_entry}': {e}"));
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            validator.validate(&parsed).unwrap_or_else(|e| {
                panic!(
                    "SPIR-V round-trip validation failed for '{expected_entry}': {}",
                    e.emit_to_string("")
                )
            });
            let ep = parsed
                .entry_points
                .iter()
                .find(|e| e.name == expected_entry)
                .expect("round-tripped SPIR-V missing entry point");
            assert_eq!(ep.stage, expected_stage);
        }

        wgsl
    }

    #[test]
    fn fragment_bool_varying_input_branch_and_select_validate_wgsl_and_spirv() {
        let mut m = empty_air_module();
        let ty_i1 = 0;
        let ty_i32 = 1;
        let ty_f32 = 2;
        let ty_v2i1 = 3;
        let ty_v2f32 = 4;
        let ty_v4f32 = 5;
        let ty_fn = 6;
        m.types = vec![
            AirType::Int(1),
            AirType::Int(32),
            AirType::Float,
            AirType::Vector {
                elem: ty_i1,
                len: 2,
            },
            AirType::Vector {
                elem: ty_f32,
                len: 2,
            },
            AirType::Vector {
                elem: ty_f32,
                len: 4,
            },
            AirType::Function {
                ret: ty_v4f32,
                params: vec![ty_v4f32, ty_i1, ty_v2i1],
                vararg: false,
            },
        ];
        // Module values:
        // 0: fn, 1: i32 0, 2: i32 1, 3: i32 2, 4: i1 true,
        // 5: f32 1.0, 6: f32 0.25, 7: v2f32 {1.0, 1.0}, 8: v2f32 {0.5, 0.5},
        // 9: v4f32 zero, 10: i32 3
        m.module_values = vec![
            AirValue {
                ty: ty_fn,
                kind: AirValueKind::Function(0),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(0)),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(1)),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(2)),
            },
            AirValue {
                ty: ty_i1,
                kind: AirValueKind::Const(AirConst::Int(1)),
            },
            AirValue {
                ty: ty_f32,
                kind: AirValueKind::Const(AirConst::Float32(1.0)),
            },
            AirValue {
                ty: ty_f32,
                kind: AirValueKind::Const(AirConst::Float32(0.25)),
            },
            AirValue {
                ty: ty_v2f32,
                kind: AirValueKind::Const(AirConst::Float32(1.0)),
            },
            AirValue {
                ty: ty_v2f32,
                kind: AirValueKind::Const(AirConst::Float32(0.5)),
            },
            AirValue {
                ty: ty_v4f32,
                kind: AirValueKind::Const(AirConst::Null),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(3)),
            },
        ];
        let base = m.module_values.len();
        let arg_pos = base;
        let arg_flag = base + 1;
        let arg_mask2 = base + 2;
        let v_inv = base + 3;
        let v_sel_f = base + 4;
        let v_zext = base + 5;
        let v_zext_f = base + 6;
        let v_sel_v2 = base + 7;
        let v_x = base + 8;
        let v_y = base + 9;
        let v_then_0 = base + 10;
        let v_then_1 = base + 11;
        let v_then_2 = base + 12;
        let v_then_3 = base + 13;
        let v_phi = base + 14;

        m.functions.push(AirFunction {
            name: "bool_varying_fragment".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_v4f32,
            param_tys: vec![ty_v4f32, ty_i1, ty_v2i1],
            is_proto: false,
            section: String::new(),
            arg_value_base: base,
            local_values: vec![
                AirValue { ty: ty_v4f32, kind: AirValueKind::Arg(0) },
                AirValue { ty: ty_i1, kind: AirValueKind::Arg(1) },
                AirValue { ty: ty_v2i1, kind: AirValueKind::Arg(2) },
                AirValue { ty: ty_i1, kind: AirValueKind::Inst },
                AirValue { ty: ty_f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_i32, kind: AirValueKind::Inst },
                AirValue { ty: ty_f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_v2f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
            ],
            blocks: vec![
                // bb0: directly branch on i1 fragment varying `arg_flag`
                AirBasicBlock {
                    insts: vec![AirInst::CondBr {
                        cond: arg_flag,
                        true_dest: 1,
                        false_dest: 2,
                    }],
                },
                // bb1: exercise xor/select/zext on scalar bool varying and vector select on bool2 varying
                AirBasicBlock {
                    insts: vec![
                        AirInst::BinOp {
                            result: v_inv,
                            ty: ty_i1,
                            op: BinOp::Xor,
                            lhs: arg_flag,
                            rhs: 4,
                        },
                        AirInst::Select {
                            result: v_sel_f,
                            ty: ty_f32,
                            cond: v_inv,
                            true_val: 5,
                            false_val: 6,
                        },
                        AirInst::Cast {
                            result: v_zext,
                            ty: ty_i32,
                            op: CastOp::ZExt,
                            operand: arg_flag,
                        },
                        AirInst::Cast {
                            result: v_zext_f,
                            ty: ty_f32,
                            op: CastOp::UiToFp,
                            operand: v_zext,
                        },
                        AirInst::Select {
                            result: v_sel_v2,
                            ty: ty_v2f32,
                            cond: arg_mask2,
                            true_val: 7,
                            false_val: 8,
                        },
                        AirInst::ExtractElement {
                            result: v_x,
                            ty: ty_f32,
                            vec: v_sel_v2,
                            index: 1,
                        },
                        AirInst::ExtractElement {
                            result: v_y,
                            ty: ty_f32,
                            vec: v_sel_v2,
                            index: 2,
                        },
                        AirInst::InsertElement {
                            result: v_then_0,
                            ty: ty_v4f32,
                            vec: 9,
                            elem: v_x,
                            index: 1,
                        },
                        AirInst::InsertElement {
                            result: v_then_1,
                            ty: ty_v4f32,
                            vec: v_then_0,
                            elem: v_y,
                            index: 2,
                        },
                        AirInst::InsertElement {
                            result: v_then_2,
                            ty: ty_v4f32,
                            vec: v_then_1,
                            elem: v_sel_f,
                            index: 3,
                        },
                        AirInst::InsertElement {
                            result: v_then_3,
                            ty: ty_v4f32,
                            vec: v_then_2,
                            elem: v_zext_f,
                            index: 10,
                        },
                        AirInst::Br { dest: 2 },
                    ],
                },
                // bb2: merge and return color0
                AirBasicBlock {
                    insts: vec![
                        AirInst::Phi {
                            result: v_phi,
                            ty: ty_v4f32,
                            incoming: vec![(v_then_3, 1), (arg_pos, 0)],
                        },
                        AirInst::Ret { val: Some(v_phi) },
                    ],
                },
            ],
            strtab_range: None,
        });

        // !air.fragment metadata matching Apple AIR fragment stage-in bool & bool2 varyings.
        m.metadata = vec![
            AirMd::Value { ty: ty_fn, val: 0 },                      // 0: fn
            AirMd::String("air.render_target".to_string()),          // 1
            AirMd::Value { ty: ty_i32, val: 1 },                     // 2: i32 0
            AirMd::String("air.arg_type_name".to_string()),          // 3
            AirMd::String("float4".to_string()),                     // 4
            AirMd::Node(vec![Some(1), Some(2), Some(2), Some(3), Some(4)]), // 5: rt0
            AirMd::Node(vec![Some(5)]),                              // 6: outputs
            AirMd::String("air.position".to_string()),               // 7
            AirMd::String("air.arg_name".to_string()),               // 8
            AirMd::String("pos".to_string()),                        // 9
            AirMd::Node(vec![Some(2), Some(7), Some(3), Some(4), Some(8), Some(9)]), // 10: arg0
            AirMd::Value { ty: ty_i32, val: 2 },                     // 11: i32 1
            AirMd::String("air.fragment_input".to_string()),         // 12
            AirMd::String("user(flag)".to_string()),                 // 13
            AirMd::String("air.flat".to_string()),                   // 14
            AirMd::String("bool".to_string()),                       // 15
            AirMd::String("flag".to_string()),                       // 16
            AirMd::Node(vec![
                Some(11), Some(12), Some(13), Some(14), Some(3), Some(15), Some(8), Some(16),
            ]), // 17: arg1
            AirMd::Value { ty: ty_i32, val: 3 },                     // 18: i32 2
            AirMd::String("user(mask_xy)".to_string()),              // 19
            AirMd::String("bool2".to_string()),                      // 20
            AirMd::String("mask_xy".to_string()),                    // 21
            AirMd::Node(vec![
                Some(18), Some(12), Some(19), Some(14), Some(3), Some(20), Some(8), Some(21),
            ]), // 22: arg2
            AirMd::Node(vec![Some(10), Some(17), Some(22)]),         // 23: inputs
            AirMd::Node(vec![Some(0), Some(6), Some(23)]),           // 24: entry
        ];
        m.named_metadata
            .insert("air.fragment".to_string(), vec![24]);

        let lowered = lower_shader(
            &m,
            "bool_varying_fragment",
            Some(ShaderStageKind::Fragment),
            &CompileOptions::default(),
        )
        .expect("bool varying fragment shader should validate cleanly in Naga");
        let wgsl = assert_valid_wgsl_and_spirv(
            &lowered,
            naga::ShaderStage::Fragment,
            "bool_varying_fragment",
        );
        assert!(
            wgsl.contains("@interpolate(flat) in_flag: u32"),
            "scalar bool varying must enter as flat u32:\n{wgsl}"
        );
        assert!(
            wgsl.contains("@interpolate(flat) in_mask_xy: vec2<u32>"),
            "vector bool varying must enter as flat vec2<u32>:\n{wgsl}"
        );
        assert!(
            wgsl.contains("in_flag != 0u"),
            "scalar bool varying must be coerced to bool before branch:\n{wgsl}"
        );
        assert!(
            wgsl.contains("in_mask_xy != vec2(0u)"),
            "vector bool varying must be coerced to vec2<bool>:\n{wgsl}"
        );
    }

    #[test]
    fn vertex_bool_attribute_input_and_output_validate_wgsl_and_spirv() {
        let mut m = empty_air_module();
        let ty_i1 = 0;
        let ty_i32 = 1;
        let ty_f32 = 2;
        let ty_v4f32 = 3;
        let ty_out = 4;
        let ty_fn = 5;
        m.types = vec![
            AirType::Int(1),
            AirType::Int(32),
            AirType::Float,
            AirType::Vector {
                elem: ty_f32,
                len: 4,
            },
            AirType::Struct {
                name: Some("vs_out".to_string()),
                packed: false,
                fields: vec![ty_v4f32, ty_i1],
            },
            AirType::Function {
                ret: ty_out,
                params: vec![ty_i1],
                vararg: false,
            },
        ];
        // Module values: 0 = fn, 1 = i32 0, 2 = i1 true, 3 = v4f32 1.0, 4 = v4f32 0.0, 5 = undef vs_out
        m.module_values = vec![
            AirValue {
                ty: ty_fn,
                kind: AirValueKind::Function(0),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(0)),
            },
            AirValue {
                ty: ty_i1,
                kind: AirValueKind::Const(AirConst::Int(1)),
            },
            AirValue {
                ty: ty_v4f32,
                kind: AirValueKind::Const(AirConst::Float32(1.0)),
            },
            AirValue {
                ty: ty_v4f32,
                kind: AirValueKind::Const(AirConst::Null),
            },
            AirValue {
                ty: ty_out,
                kind: AirValueKind::Const(AirConst::Undef),
            },
        ];
        let base = m.module_values.len();
        let arg_enabled = base;
        let v_not = base + 1;
        let v_phi = base + 2;
        let v_ins0 = base + 3;
        let v_ins1 = base + 4;

        m.functions.push(AirFunction {
            name: "bool_attr_vertex".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_out,
            param_tys: vec![ty_i1],
            is_proto: false,
            section: String::new(),
            arg_value_base: base,
            local_values: vec![
                AirValue { ty: ty_i1, kind: AirValueKind::Arg(0) },
                AirValue { ty: ty_i1, kind: AirValueKind::Inst },
                AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_out, kind: AirValueKind::Inst },
                AirValue { ty: ty_out, kind: AirValueKind::Inst },
            ],
            blocks: vec![
                AirBasicBlock {
                    insts: vec![AirInst::CondBr {
                        cond: arg_enabled,
                        true_dest: 1,
                        false_dest: 2,
                    }],
                },
                AirBasicBlock {
                    insts: vec![AirInst::Br { dest: 2 }],
                },
                AirBasicBlock {
                    insts: vec![
                        AirInst::Phi {
                            result: v_phi,
                            ty: ty_v4f32,
                            incoming: vec![(3, 1), (4, 0)],
                        },
                        AirInst::BinOp {
                            result: v_not,
                            ty: ty_i1,
                            op: BinOp::Xor,
                            lhs: arg_enabled,
                            rhs: 2,
                        },
                        AirInst::InsertValue {
                            result: v_ins0,
                            ty: ty_out,
                            agg: 5,
                            elem: v_phi,
                            indices: vec![0],
                        },
                        AirInst::InsertValue {
                            result: v_ins1,
                            ty: ty_out,
                            agg: v_ins0,
                            elem: v_not,
                            indices: vec![1],
                        },
                        AirInst::Ret { val: Some(v_ins1) },
                    ],
                },
            ],
            strtab_range: None,
        });

        m.metadata = vec![
            AirMd::Value { ty: ty_fn, val: 0 },                      // 0
            AirMd::String("air.position".to_string()),               // 1
            AirMd::String("air.vertex_output".to_string()),          // 2
            AirMd::String("user(enabled)".to_string()),              // 3
            AirMd::String("air.arg_type_name".to_string()),          // 4
            AirMd::String("bool".to_string()),                       // 5
            AirMd::String("air.arg_name".to_string()),               // 6
            AirMd::String("enabled".to_string()),                    // 7
            AirMd::Node(vec![Some(1)]),                              // 8: out0 position
            AirMd::Node(vec![Some(2), Some(3), Some(4), Some(5), Some(6), Some(7)]), // 9: out1 bool
            AirMd::Node(vec![Some(8), Some(9)]),                     // 10: outputs
            AirMd::Value { ty: ty_i32, val: 1 },                     // 11: i32 0
            AirMd::String("air.vertex_input".to_string()),           // 12
            AirMd::String("air.location_index".to_string()),         // 13
            AirMd::Node(vec![
                Some(11), Some(12), Some(13), Some(11), Some(4), Some(5), Some(6), Some(7),
            ]), // 14: arg0 attr(0) bool
            AirMd::Node(vec![Some(14)]),                             // 15: inputs
            AirMd::Node(vec![Some(0), Some(10), Some(15)]),          // 16: entry
        ];
        m.named_metadata
            .insert("air.vertex".to_string(), vec![16]);

        let lowered = lower_shader(
            &m,
            "bool_attr_vertex",
            Some(ShaderStageKind::Vertex),
            &CompileOptions::default(),
        )
        .expect("bool attribute vertex shader should validate cleanly in Naga");
        let wgsl = assert_valid_wgsl_and_spirv(
            &lowered,
            naga::ShaderStage::Vertex,
            "bool_attr_vertex",
        );
        assert!(
            wgsl.contains("@location(0) in_enabled: u32"),
            "bool vertex attribute must enter as u32:\n{wgsl}"
        );
        assert!(
            wgsl.contains("@location(0) @interpolate(flat) enabled: u32"),
            "bool vertex output must exit as flat u32:\n{wgsl}"
        );
    }

    #[test]
    fn fptoui_i1_and_bool_arith_conditions_validate_wgsl_and_spirv() {
        let mut m = empty_air_module();
        let ty_void = 0;
        let ty_i1 = 1;
        let ty_i32 = 2;
        let ty_f32 = 3;
        let ty_ptr_f32 = 4;
        let ty_fn = 5;
        m.types = vec![
            AirType::Void,
            AirType::Int(1),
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
        // Module values: 0 = fn, 1 = i32 0, 2 = f32 1.0, 3 = f32 2.0, 4 = i32 7
        m.module_values = vec![
            AirValue {
                ty: ty_fn,
                kind: AirValueKind::Function(0),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(0)),
            },
            AirValue {
                ty: ty_f32,
                kind: AirValueKind::Const(AirConst::Float32(1.0)),
            },
            AirValue {
                ty: ty_f32,
                kind: AirValueKind::Const(AirConst::Float32(2.0)),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(7)),
            },
        ];
        let base = m.module_values.len();
        let arg_buf = base;
        let v_ld = base + 1;
        let v_b1 = base + 2;
        let v_b2 = base + 3;
        let v_badd = base + 4;
        let v_bmul = base + 5;
        let v_sel = base + 6;
        let v_phi = base + 7;

        m.functions.push(AirFunction {
            name: "bool_casts_and_conds".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_f32],
            is_proto: false,
            section: String::new(),
            arg_value_base: base,
            local_values: vec![
                AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(0) },
                AirValue { ty: ty_f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_i1, kind: AirValueKind::Inst },
                AirValue { ty: ty_i1, kind: AirValueKind::Inst },
                AirValue { ty: ty_i1, kind: AirValueKind::Inst },
                AirValue { ty: ty_i1, kind: AirValueKind::Inst },
                AirValue { ty: ty_f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            ],
            blocks: vec![
                AirBasicBlock {
                    insts: vec![
                        AirInst::Load {
                            result: v_ld,
                            ty: ty_f32,
                            ptr: arg_buf,
                            align: 4,
                        },
                        AirInst::Cast {
                            result: v_b1,
                            ty: ty_i1,
                            op: CastOp::FpToUi,
                            operand: v_ld,
                        },
                        AirInst::Cast {
                            result: v_b2,
                            ty: ty_i1,
                            op: CastOp::FpToSi,
                            operand: v_ld,
                        },
                        AirInst::BinOp {
                            result: v_badd,
                            ty: ty_i1,
                            op: BinOp::Add,
                            lhs: v_b1,
                            rhs: v_b2,
                        },
                        AirInst::BinOp {
                            result: v_bmul,
                            ty: ty_i1,
                            op: BinOp::Mul,
                            lhs: v_badd,
                            rhs: v_b1,
                        },
                        AirInst::Select {
                            result: v_sel,
                            ty: ty_f32,
                            cond: v_bmul,
                            true_val: 2,
                            false_val: 3,
                        },
                        AirInst::CondBr {
                            cond: v_b1,
                            true_dest: 1,
                            false_dest: 2,
                        },
                    ],
                },
                AirBasicBlock {
                    insts: vec![AirInst::Br { dest: 2 }],
                },
                AirBasicBlock {
                    insts: vec![
                        AirInst::Phi {
                            result: v_phi,
                            ty: ty_f32,
                            incoming: vec![(v_sel, 1), (2, 0)],
                        },
                        AirInst::Store {
                            ptr: arg_buf,
                            val: v_phi,
                            align: 4,
                        },
                        AirInst::Ret { val: None },
                    ],
                },
            ],
            strtab_range: None,
        });

        m.metadata = vec![
            AirMd::Value { ty: ty_fn, val: 0 },
            AirMd::String("air.buffer".to_string()),
            AirMd::String("air.location_index".to_string()),
            AirMd::Value { ty: ty_i32, val: 1 },
            AirMd::Node(vec![Some(3), Some(1), Some(2), Some(3)]),
            AirMd::Node(vec![Some(4)]),
            AirMd::Node(vec![Some(0), None, Some(5)]),
        ];
        m.named_metadata
            .insert("air.kernel".to_string(), vec![6]);

        let lowered = lower_kernel(
            &m,
            "bool_casts_and_conds",
            &CompileOptions {
                workgroup_size: [1, 1, 1],
                ..Default::default()
            },
        )
        .expect("fptoui/fptosi to i1 and i1 binops should validate cleanly in Naga");
        assert_valid_wgsl_and_spirv(
            &lowered,
            naga::ShaderStage::Compute,
            "bool_casts_and_conds",
        );
    }

    fn build_const_struct_compute_module(
        struct_words: u32,
        dynamic_index: bool,
        second_const_struct: bool,
    ) -> AirModule {
        let mut m = empty_air_module();
        let ty_void = 0usize;
        let ty_i32 = 1usize;
        let ty_f32 = 2usize;
        let ty_dev_f32_ptr = 3usize;
        let ty_const_struct = 4usize;
        let ty_const_ptr = 5usize;
        let ty_f32_const_ptr = 6usize;
        let ty_fn = 7usize;

        let struct_fields = vec![ty_f32; struct_words as usize];
        let mut params = vec![ty_dev_f32_ptr, ty_const_ptr];
        if second_const_struct {
            params.push(ty_const_ptr);
        }
        if dynamic_index {
            params.push(ty_i32);
        }

        m.types = vec![
            AirType::Void,
            AirType::Int(32),
            AirType::Float,
            AirType::Pointer {
                pointee: Some(ty_f32),
                addr_space: 1,
            },
            AirType::Struct {
                name: Some("Params".to_string()),
                packed: false,
                fields: struct_fields,
            },
            AirType::Pointer {
                pointee: Some(ty_const_struct),
                addr_space: 2,
            },
            AirType::Pointer {
                pointee: Some(ty_f32),
                addr_space: 2,
            },
            AirType::Function {
                ret: ty_void,
                params: params.clone(),
                vararg: false,
            },
        ];

        // Module values:
        // 0 = fn
        // 1 = i32 0
        // 2 = i32 1
        // 3 = i32 2
        // 4 = i32 (struct_words - 1)
        // 5 = i32 (struct_words * 4)  (air.buffer_size)
        m.module_values = vec![
            AirValue {
                ty: ty_fn,
                kind: AirValueKind::Function(0),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(0)),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(1)),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(2)),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int((struct_words - 1) as u64)),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int((struct_words * 4) as u64)),
            },
        ];

        let arg_base = 6usize;
        let arg_out = arg_base;
        let arg_params = arg_base + 1;
        let arg_params2 = if second_const_struct {
            Some(arg_base + 2)
        } else {
            None
        };
        let arg_tid = if dynamic_index {
            Some(arg_base + 2 + usize::from(second_const_struct))
        } else {
            None
        };

        let mut local_values: Vec<AirValue> = params
            .iter()
            .enumerate()
            .map(|(i, &ty)| AirValue {
                ty,
                kind: AirValueKind::Arg(i),
            })
            .collect();
        let mut alloc = |ty: usize| {
            let id = arg_base + local_values.len();
            local_values.push(AirValue {
                ty,
                kind: AirValueKind::Inst,
            });
            id
        };

        let mut insts = Vec::new();
        let mut v_sum;

        if let Some(tid) = arg_tid {
            // Dynamically index into the constant buffer as f32* via GEP(tid).
            let v_cast = alloc(ty_f32_const_ptr);
            let v_gep_dyn = alloc(ty_f32_const_ptr);
            v_sum = alloc(ty_f32);
            insts.push(AirInst::Cast {
                result: v_cast,
                ty: ty_f32_const_ptr,
                op: CastOp::BitCast,
                operand: arg_params,
            });
            insts.push(AirInst::Gep {
                result: v_gep_dyn,
                ty: ty_f32_const_ptr,
                source_elem_ty: Some(ty_f32),
                base: v_cast,
                indices: vec![tid],
            });
            insts.push(AirInst::Load {
                result: v_sum,
                ty: ty_f32,
                ptr: v_gep_dyn,
                align: 4,
            });
        } else {
            let v_gep0 = alloc(ty_f32_const_ptr);
            let v_ld0 = alloc(ty_f32);
            let v_gep_last = alloc(ty_f32_const_ptr);
            let v_ld_last = alloc(ty_f32);
            v_sum = alloc(ty_f32);
            insts.push(AirInst::Gep {
                result: v_gep0,
                ty: ty_f32_const_ptr,
                source_elem_ty: Some(ty_const_struct),
                base: arg_params,
                indices: vec![1, 1], // field 0
            });
            insts.push(AirInst::Load {
                result: v_ld0,
                ty: ty_f32,
                ptr: v_gep0,
                align: 4,
            });
            insts.push(AirInst::Gep {
                result: v_gep_last,
                ty: ty_f32_const_ptr,
                source_elem_ty: Some(ty_const_struct),
                base: arg_params,
                indices: vec![1, 4], // field (struct_words - 1)
            });
            insts.push(AirInst::Load {
                result: v_ld_last,
                ty: ty_f32,
                ptr: v_gep_last,
                align: 4,
            });
            insts.push(AirInst::BinOp {
                result: v_sum,
                ty: ty_f32,
                op: BinOp::FAdd,
                lhs: v_ld0,
                rhs: v_ld_last,
            });
        }

        if let Some(p2) = arg_params2 {
            let v_p2_gep = alloc(ty_f32_const_ptr);
            let v_p2_ld = alloc(ty_f32);
            let v_sum2 = alloc(ty_f32);
            insts.push(AirInst::Gep {
                result: v_p2_gep,
                ty: ty_f32_const_ptr,
                source_elem_ty: Some(ty_const_struct),
                base: p2,
                indices: vec![1, 1],
            });
            insts.push(AirInst::Load {
                result: v_p2_ld,
                ty: ty_f32,
                ptr: v_p2_gep,
                align: 4,
            });
            insts.push(AirInst::BinOp {
                result: v_sum2,
                ty: ty_f32,
                op: BinOp::FAdd,
                lhs: v_sum,
                rhs: v_p2_ld,
            });
            v_sum = v_sum2;
        }

        insts.push(AirInst::Store {
            ptr: arg_out,
            val: v_sum,
            align: 4,
        });
        insts.push(AirInst::Ret { val: None });

        m.functions.push(AirFunction {
            name: "const_struct_kernel".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: params,
            is_proto: false,
            section: String::new(),
            arg_value_base: arg_base,
            local_values,
            blocks: vec![AirBasicBlock { insts }],
            strtab_range: None,
        });

        // Metadata entries:
        // 0: fn val
        // 1: "air.buffer"
        // 2: "air.location_index"
        // 3: "air.address_space"
        // 4: "air.read"
        // 5: "air.read_write"
        // 6: "air.buffer_size"
        // 7: i32 0 (val 1)
        // 8: i32 1 (val 2)
        // 9: i32 2 (val 3)
        // 10: i32 (struct_words * 4) (val 5)
        // 11: "air.thread_position_in_grid"
        m.metadata = vec![
            AirMd::Value { ty: ty_fn, val: 0 },
            AirMd::String("air.buffer".to_string()),
            AirMd::String("air.location_index".to_string()),
            AirMd::String("air.address_space".to_string()),
            AirMd::String("air.read".to_string()),
            AirMd::String("air.read_write".to_string()),
            AirMd::String("air.buffer_size".to_string()),
            AirMd::Value { ty: ty_i32, val: 1 },
            AirMd::Value { ty: ty_i32, val: 2 },
            AirMd::Value { ty: ty_i32, val: 3 },
            AirMd::Value { ty: ty_i32, val: 5 },
            AirMd::String("air.thread_position_in_grid".to_string()),
        ];

        // Arg 0: device rw buffer(0)
        let md_arg0 = m.metadata.len();
        m.metadata.push(AirMd::Node(vec![
            Some(7),
            Some(1),
            Some(2),
            Some(7),
            Some(3),
            Some(8),
            Some(5),
        ]));
        // Arg 1: constant ro buffer(1), buffer_size = struct_words * 4
        let md_arg1 = m.metadata.len();
        m.metadata.push(AirMd::Node(vec![
            Some(8),
            Some(1),
            Some(2),
            Some(8),
            Some(3),
            Some(9),
            Some(4),
            Some(6),
            Some(10),
        ]));
        let mut arg_list = vec![Some(md_arg0), Some(md_arg1)];

        if second_const_struct {
            let md_arg2 = m.metadata.len();
            m.metadata.push(AirMd::Node(vec![
                Some(9),
                Some(1),
                Some(2),
                Some(9),
                Some(3),
                Some(9),
                Some(4),
                Some(6),
                Some(10),
            ]));
            arg_list.push(Some(md_arg2));
        }
        if dynamic_index {
            let tid_idx_md = if second_const_struct {
                // val for 3 not needed since dynamic_index & second_const_struct aren't combined
                9
            } else {
                9
            };
            let md_tid = m.metadata.len();
            m.metadata
                .push(AirMd::Node(vec![Some(tid_idx_md), Some(11)]));
            arg_list.push(Some(md_tid));
        }

        let md_inputs = m.metadata.len();
        m.metadata.push(AirMd::Node(arg_list));
        let md_kernel = m.metadata.len();
        m.metadata
            .push(AirMd::Node(vec![Some(0), None, Some(md_inputs)]));
        m.named_metadata
            .insert("air.kernel".to_string(), vec![md_kernel]);
        m
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn spirv_has_push_constant_var(words: &[u32]) -> bool {
        const OP_VARIABLE: u16 = 59;
        const STORAGE_CLASS_PUSH_CONSTANT: u32 = 9;
        let mut pos = 5usize;
        while pos < words.len() {
            let hdr = words[pos];
            let wc = (hdr >> 16) as usize;
            let op = (hdr & 0xFFFF) as u16;
            if wc == 0 || pos + wc > words.len() {
                break;
            }
            if op == OP_VARIABLE && wc >= 4 && words[pos + 3] == STORAGE_CLASS_PUSH_CONSTANT {
                return true;
            }
            pos += wc;
        }
        false
    }

    #[test]
    fn immediate_address_space_is_opt_in_and_validates_wgsl_and_spirv() {
        let m = build_const_struct_compute_module(8, false, false); // 32B constant struct

        // 1. Default options: immediate lowering MUST be disabled (100% unchanged).
        let default_lowered = lower_kernel(
            &m,
            "const_struct_kernel",
            &CompileOptions {
                workgroup_size: [1, 1, 1],
                ..Default::default()
            },
        )
        .expect("default lowering should succeed");
        assert_eq!(default_lowered.immediate_buffer, None);
        assert_eq!(default_lowered.bindings.len(), 2);
        let default_wgsl = assert_valid_wgsl_and_spirv(
            &default_lowered,
            naga::ShaderStage::Compute,
            "const_struct_kernel",
        );
        assert!(!default_wgsl.contains("immediate_address_space"));
        assert!(!default_wgsl.contains("var<immediate>"));
        #[cfg(not(target_arch = "wasm32"))]
        {
            let spv = crate::to_spirv(&default_lowered).expect("default spirv");
            assert!(!spirv_has_push_constant_var(&spv));
        }

        // 2. Opt-in `max_immediate_bytes: 256`: promotes 32B constant struct at slot 1.
        let imm_lowered = lower_kernel(
            &m,
            "const_struct_kernel",
            &CompileOptions {
                workgroup_size: [1, 1, 1],
                max_immediate_bytes: MAX_IMMEDIATE_BYTES,
                ..Default::default()
            },
        )
        .expect("opt-in immediate lowering should succeed");
        assert_eq!(
            imm_lowered.immediate_buffer,
            Some(ImmediateBufferInfo {
                slot: 1,
                size_bytes: 32,
            })
        );
        assert_eq!(imm_lowered.bindings.len(), 1);
        assert_eq!(imm_lowered.bindings[0].binding, 0);

        let imm_wgsl = assert_valid_wgsl_and_spirv(
            &imm_lowered,
            naga::ShaderStage::Compute,
            "const_struct_kernel",
        );
        assert!(
            imm_wgsl.starts_with("requires immediate_address_space;\n"),
            "expected immediate_address_space directive:\n{imm_wgsl}"
        );
        assert!(
            imm_wgsl.contains("var<immediate> imm_buf_1"),
            "expected immediate global variable:\n{imm_wgsl}"
        );

        #[cfg(not(target_arch = "wasm32"))]
        {
            // Round-trip parse and validate emitted WGSL via Naga v31 frontend.
            let parsed_wgsl = naga::front::wgsl::parse_str(&imm_wgsl)
                .unwrap_or_else(|e| panic!("WGSL parse failed:\n{}", e.emit_to_string(&imm_wgsl)));
            let mut wgsl_val = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::IMMEDIATES,
            );
            wgsl_val.validate(&parsed_wgsl).unwrap_or_else(|e| {
                panic!(
                    "WGSL validation failed:\n{}",
                    e.emit_to_string(&imm_wgsl)
                )
            });

            // Verify PushConstant storage class in emitted SPIR-V.
            let spv = crate::to_spirv(&imm_lowered).expect("immediate spirv");
            assert!(
                spirv_has_push_constant_var(&spv),
                "expected PushConstant OpVariable in SPIR-V output"
            );
        }
    }

    #[test]
    fn immediate_address_space_respects_size_limit_dynamic_index_and_single_block_cap() {
        let opt_in = CompileOptions {
            workgroup_size: [1, 1, 1],
            max_immediate_bytes: MAX_IMMEDIATE_BYTES,
            ..Default::default()
        };

        // 1. Constant struct > 256B (65 words = 260B) MUST stay a storage buffer.
        let oversized = build_const_struct_compute_module(65, false, false);
        let lowered_over =
            lower_kernel(&oversized, "const_struct_kernel", &opt_in).expect("oversized lowers");
        assert_eq!(lowered_over.immediate_buffer, None);
        assert_eq!(lowered_over.bindings.len(), 2);
        let over_wgsl = assert_valid_wgsl_and_spirv(
            &lowered_over,
            naga::ShaderStage::Compute,
            "const_struct_kernel",
        );
        assert!(!over_wgsl.contains("var<immediate>"));

        // 2. Dynamically indexed constant buffer MUST stay a storage buffer.
        let dyn_mod = build_const_struct_compute_module(8, true, false);
        let lowered_dyn =
            lower_kernel(&dyn_mod, "const_struct_kernel", &opt_in).expect("dynamic lowers");
        assert_eq!(lowered_dyn.immediate_buffer, None);
        assert_eq!(lowered_dyn.bindings.len(), 2);
        let dyn_wgsl = assert_valid_wgsl_and_spirv(
            &lowered_dyn,
            naga::ShaderStage::Compute,
            "const_struct_kernel",
        );
        assert!(!dyn_wgsl.contains("var<immediate>"));

        // 3. Two small constant structs (slots 1 and 2): promote ONLY slot 1, keep slot 2 storage.
        let two_mod = build_const_struct_compute_module(4, false, true);
        let lowered_two =
            lower_kernel(&two_mod, "const_struct_kernel", &opt_in).expect("two structs lower");
        assert_eq!(
            lowered_two.immediate_buffer,
            Some(ImmediateBufferInfo {
                slot: 1,
                size_bytes: 16,
            })
        );
        assert_eq!(lowered_two.bindings.len(), 2);
        assert_eq!(lowered_two.bindings[0].binding, 0);
        assert_eq!(lowered_two.bindings[1].binding, 2);
        let two_wgsl = assert_valid_wgsl_and_spirv(
            &lowered_two,
            naga::ShaderStage::Compute,
            "const_struct_kernel",
        );
        assert!(two_wgsl.contains("var<immediate> imm_buf_1"));
        assert!(two_wgsl.contains("@binding(2)"));
    }
}
