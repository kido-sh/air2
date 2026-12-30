// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Direct Apple AIR bitcode -> `naga::Module` IR translator (`air2naga`).
//!
//! Emits validated Naga IR directly from decoded Apple AIR shaders,
//! unlocking both WebGPU WGSL (`naga::back::wgsl`) and SPIR-V (`naga::back::spv`)
//! from a single pure-Rust, zero-LLVM frontend.

mod cfg;
mod expr;
mod helper_fn;
mod i64_math;
mod intrinsics;
mod memory;
mod ptr;
mod reroll;
mod setup;
mod simdgroup_matrix;
mod subgroups;
mod types;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet, HashMap};

use air2_core::air_ir::{
    AirBuiltin, AirFunction, AirInst, AirModule, AirType, AirValue, AirValueKind, BlockId,
    FuncConstMeta, FunctionConstantValue, TypeId, ValueId,
};
use air2_core::caps::SubgroupMatrixTier;
use air2_core::cfg::CfgInfo;
use air2_core::error::AirError;
use air2_core::graphics_ir::{
    parse_air_entry, ConstexprSamplerState, ShaderArgKind, ShaderEntryMeta, ShaderStageKind,
    TextureDim, TextureSampleKind,
};
use air2_core::quirks::{recommended_limits_from_quirks, GpuQuirkFlags};
use air2_core::refusal::{Air2Refusal, RefusalReason};

use crate::graphics::{to_naga_stage, GraphicsReflection, PendingColorInput, StageReturnPlan};

pub(crate) use air2_lower::{
    for_each_inst_operand, sanitize_ident, ConstOffset, LirTgSlot, MemoryUsagePrescan,
    StorageElemKind,
};
#[cfg(test)]
pub(super) use air2_lower::inline;
pub(super) use air2_lower::{
    prepare_program, DEFAULT_MAX_WORKGROUP_BYTES, DEF_DYN_TG_BYTES, DEF_WG_SIZE,
    HARD_MAX_WORKGROUP_BYTES, MAX_ALLOCA_BYTES, MAX_ARRAY_LEN, MAX_MEMOP_UNROLL_BYTES,
    MAX_MULTI_PTR_BASES, MAX_RECURSION_DEPTH, MAX_TOTAL_ALLOCA_BYTES, MAX_TOTAL_CONST_GLOBAL_WORDS,
    MAX_UNROLLED_AGG_ELEMS, WEBGPU_MIN_WG_MEM,
};
/// Maximum byte size supported for Naga `AddressSpace::Immediate` (`64 * 4` bytes).
pub const MAX_IMMEDIATE_BYTES: u32 = air2_lower::MAX_IMMEDIATE_BYTES;
pub(crate) use self::types::{add_type, to_vec_size};
use self::helper_fn::HelperKey;

pub(super) const MAX_NAGA_EXPRS: usize = 131_072;

pub(super) const U8_MASK: u32 = 0xFF;
pub(super) const U16_MASK: u32 = 0xFFFF;
pub(super) const BYTE_SPLAT_MUL: u32 = 0x0101_0101;
pub(super) const SG32_LANE_MASK: u32 = 31;
pub(super) const SG32_BASE_MASK: u32 = 0xFFFF_FFE0;

pub(super) const F32_ABS_MASK: u32 = 0x7FFF_FFFF;
pub(super) const F32_SIGN_MASK: u32 = 0x8000_0000;
pub(super) const F32_EXP_MASK: u32 = 0x7F80_0000;
pub(super) const F32_EXP_BIAS: i32 = 127;
pub(super) const F32_EXP_SHIFT: u32 = 23;
pub(super) const F32_EXP_ALL1: u32 = 0xFF;
pub(super) const BF16_ROUND_BIAS: u32 = 0x7FFF;
pub(super) const BF16_QNAN_BITS: u32 = 0x7FC0;
pub(super) const F16_EXP_MASK: u16 = 0x1F;
pub(super) const F16_FRAC_MASK: u16 = 0x03FF;
pub(super) const F16_IMP_BIT: u32 = 0x0400;
pub(super) const F16_EXP_MAX: u32 = 31;
pub(super) const F16_SUBNORM_BIAS: i32 = 14;
pub(super) const F16_TO_F32_EXP: u32 = 112;
pub(super) const F16_TO_F32_FRAC: u32 = 13;

pub(super) const MMA_VEC2_BYTES: u32 = 8;
pub(super) const MMA_PP_VEC2S: u32 = 144;
pub(super) const MMA_DUAL_VEC2S: u32 = 72;
pub(super) const MMA_SINGLE_VEC2S: u32 = 40;
pub(super) const SGM_STAGE_FLOATS: u32 = 192;

pub(super) type PhiBlockEntry = (ValueId, TypeId, Vec<(ValueId, BlockId)>);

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
    /// Maximum total threadgroup / workgroup shared memory budget in bytes.
    /// `0` defaults to `32768` bytes; non-zero values are capped at `65536` bytes.
    pub max_workgroup_memory: u32,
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
    /// Allow SPIR-V `Capability ClipDistance` (`[[clip_distance]]` vertex output).
    /// Enabled by default; set false for GPUs lacking `shaderClipDistance` (Mali PanVK, V3D).
    pub allow_clip_distance: bool,
    /// Allow writable storage buffers or storage textures in vertex shaders.
    /// Enabled by default; set false for GPUs lacking `vertexPipelineStoresAndAtomics` and WGSL.
    pub allow_vertex_stores: bool,
    /// Allow fragment `[[color(n)]]` framebuffer fetch input attachment lowering.
    /// Enabled by default; set false when target runtime forbids framebuffer fetch.
    pub allow_framebuffer_fetch: bool,
    /// Allow `acceleration_structure` bindings and ray query intrinsics.
    /// Enabled by default for standalone lowering; gated from `caps.has_ray_query` on SPIR-V.
    pub allow_ray_query: bool,
    /// Allow SPIR-V `StorageImageReadWithoutFormat` (rewrite readable storage images to Unknown).
    /// Enabled by default; set false for GPUs lacking `shaderStorageImageReadWithoutFormat` (ANV, V3D).
    pub allow_storage_image_read_without_format: bool,
    /// Optional cap on static compute workgroup invocations (`workgroup_size[0]*[1]*[2]`).
    /// `0` disables the invocation cap check.
    pub max_workgroup_invocations: u32,
    /// Optional cap on active storage buffer bindings per shader stage (e.g., 10 for Dawn).
    /// `0` disables the binding count cap check.
    pub max_storage_buffers_per_stage: u32,
    /// Resolved GPU driver quirk flags controlling conservative capability and lowering gates.
    pub quirk_flags: GpuQuirkFlags,
    /// Enable native 64-bit integer (`OpTypeInt 64` / `Capability Int64`) lowering on SPIR-V.
    /// Disabled by default for WebGPU WGSL and GPUs without `shaderInt64`.
    pub has_int64: bool,
    /// Enable native 16-bit floating-point (`OpTypeFloat 16` / `Capability Float16`) lowering
    /// on SPIR-V. Disabled by default for WebGPU WGSL and conservative targets.
    pub has_float16: bool,
    /// Target advertises 16-bit storage buffer access (`StorageBuffer16BitAccess`).
    /// Disabled by default for WebGPU WGSL and conservative targets.
    pub has_storage_16bit: bool,
    /// Target advertises Vulkan 1.2 `shaderSubgroupExtendedTypes` (64-bit / 16-bit
    /// `OpGroupNonUniform*` operations). Disabled by default for conservative targets.
    pub has_subgroup_extended_types: bool,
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
            max_workgroup_memory: 0,
            bind_group: 0,
            fragment_bind_group: 1,
            varying_locations: BTreeMap::new(),
            storage_texture_formats: BTreeMap::new(),
            allow_non_wgsl_builtins: false,
            allow_stencil_export: false,
            allow_clip_distance: true,
            allow_vertex_stores: true,
            allow_framebuffer_fetch: true,
            allow_ray_query: true,
            allow_storage_image_read_without_format: true,
            max_workgroup_invocations: 0,
            max_storage_buffers_per_stage: 0,
            quirk_flags: GpuQuirkFlags::NONE,
            has_int64: false,
            has_float16: false,
            has_storage_16bit: false,
            has_subgroup_extended_types: false,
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

    /// Resolve effective total workgroup shared memory limit in bytes.
    /// `0` defaults to 32 KiB; non-zero values are capped at 64 KiB.
    pub fn effective_max_workgroup_memory(&self) -> u32 {
        if self.max_workgroup_memory == 0 {
            DEFAULT_MAX_WORKGROUP_BYTES
        } else {
            self.max_workgroup_memory.min(HARD_MAX_WORKGROUP_BYTES)
        }
    }

    /// Apply hardware capability flags from `TargetCaps` for Vulkan SPIR-V targets.
    pub fn apply_spirv_target_caps(&mut self, caps: &air2_core::TargetCaps) {
        self.has_int64 = caps.has_int64;
        self.has_float16 = caps.has_float16;
        self.has_storage_16bit = caps.has_storage_16bit;
        self.has_subgroup_extended_types = caps.has_subgroup_extended_types;
        self.allow_stencil_export = caps.has_stencil_export;
        self.allow_clip_distance = caps.has_clip_distance;
        self.allow_vertex_stores = caps.has_vertex_stores_and_atomics;
        self.allow_ray_query = caps.has_ray_query;
        self.allow_storage_image_read_without_format = caps.has_storage_image_read_without_format;
        self.max_immediate_bytes = caps.max_immediate_bytes;
        if caps.max_workgroup_memory > 0 {
            self.max_workgroup_memory = caps.max_workgroup_memory;
            self.dynamic_threadgroup_bytes = self
                .dynamic_threadgroup_bytes
                .min(caps.max_workgroup_memory);
        }
        let combined_quirks = self.quirk_flags | caps.quirk_flags;
        if !combined_quirks.is_empty() {
            self.apply_quirks(combined_quirks);
        }
    }

    /// Apply conservative lowering limits and capability gates implied by [`GpuQuirkFlags`].
    pub fn apply_quirks(&mut self, quirks: GpuQuirkFlags) {
        self.quirk_flags |= quirks;
        if quirks.contains(GpuQuirkFlags::NO_SHADER_INT64) {
            self.has_int64 = false;
        }
        if quirks.contains(GpuQuirkFlags::NO_SUBGROUP_EXTENDED_TYPES) {
            self.has_subgroup_extended_types = false;
        }
        if quirks.contains(GpuQuirkFlags::REQUIRE_EXPLICIT_STORAGE_IMAGE_FORMAT) {
            self.allow_storage_image_read_without_format = false;
        }
        if quirks.contains(GpuQuirkFlags::DISABLE_CLIP_DISTANCE) {
            self.allow_clip_distance = false;
        }
        if quirks.contains(GpuQuirkFlags::DISABLE_VERTEX_STORES) {
            self.allow_vertex_stores = false;
        }
        if quirks.contains(GpuQuirkFlags::DISABLE_SUBGROUPS) {
            self.matrix_tier = SubgroupMatrixTier::Baseline;
        }
        if quirks.contains(GpuQuirkFlags::CAP_STORAGE_BUFFERS_10)
            && (self.max_storage_buffers_per_stage == 0 || self.max_storage_buffers_per_stage > 10)
        {
            self.max_storage_buffers_per_stage = 10;
        }
        let (_, rec_wg_mem, rec_wg_inv) = recommended_limits_from_quirks(quirks);
        if quirks.contains(GpuQuirkFlags::CAP_WORKGROUP_MEM_16K)
            && (self.max_workgroup_memory == 0 || self.max_workgroup_memory > rec_wg_mem)
        {
            self.max_workgroup_memory = rec_wg_mem;
            self.dynamic_threadgroup_bytes = self.dynamic_threadgroup_bytes.min(rec_wg_mem);
        }
        if quirks.contains(GpuQuirkFlags::CAP_WORKGROUP_INVOCATIONS_256)
            && (self.max_workgroup_invocations == 0 || self.max_workgroup_invocations > rec_wg_inv)
        {
            self.max_workgroup_invocations = rec_wg_inv;
        }
    }

    /// Convert into backend-agnostic [`air2_lower::AirLowerOptions`].
    pub fn to_air_lower_options(&self) -> air2_lower::AirLowerOptions {
        let mut opts = air2_lower::AirLowerOptions {
            workgroup_size: self.workgroup_size,
            function_constants: self.function_constants.clone(),
            emit_overrides_for_unspecified: self.emit_overrides_for_unspecified,
            dynamic_threadgroup_bytes: self.dynamic_threadgroup_bytes,
            max_workgroup_memory: self.max_workgroup_memory,
            bind_group: self.bind_group,
            fragment_bind_group: self.fragment_bind_group,
            pointer_model: air2_lower::PointerModel::Bindful,
            has_int64: self.has_int64,
            has_float16: self.has_float16,
            has_storage_16bit: self.has_storage_16bit,
            has_subgroup_extended_types: self.has_subgroup_extended_types,
            has_storage_image_read_without_format: self.allow_storage_image_read_without_format,
            has_clip_distance: self.allow_clip_distance,
            has_vertex_stores_and_atomics: self.allow_vertex_stores,
            has_ray_query: self.allow_ray_query,
            allow_non_wgsl_builtins: self.allow_non_wgsl_builtins,
            allow_stencil_export: self.allow_stencil_export,
            allow_framebuffer_fetch: self.allow_framebuffer_fetch,
            max_workgroup_invocations: self.max_workgroup_invocations,
            quirk_flags: self.quirk_flags,
            matrix_tier: self.matrix_tier,
            grid_size: self.grid_size,
            local_size_spec_id_base: self.local_size_spec_id_base,
            max_immediate_bytes: self.max_immediate_bytes,
            ..Default::default()
        };
        if !self.quirk_flags.is_empty() {
            opts.apply_quirks(self.quirk_flags);
        }
        opts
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
    pub tg_slots: Vec<LirTgSlot>,
    pub immediate_buffer: Option<ImmediateBufferInfo>,
    pub graphics: GraphicsReflection,
    pub function_constants: Vec<u32>,
    pub uses_subgroups: bool,
    pub uses_subgroup_matrix: bool,
    pub uses_ray_query: bool,
    pub allow_storage_image_read_without_format: bool,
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

    // Analyze the call graph, outline eligible repeated helpers for Naga `OpFunction` emission,
    // inline all other callees, and simplify correlated branches before CFG structurization.
    let prepared = prepare_program(air, entry_meta.fn_idx)?;
    let fc_map = air.parse_function_constants()?;

    let mut ctx = LowerCtx::new(
        air,
        &prepared.entry,
        &prepared.helpers,
        &entry_meta,
        &fc_map,
        options,
    )?;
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
        tg_slots: ctx.tg_slots,
        immediate_buffer: ctx.immediate_buffer,
        graphics: ctx.graphics,
        function_constants: ctx.used_fc_ids.into_iter().collect(),
        uses_subgroups,
        uses_subgroup_matrix,
        uses_ray_query,
        allow_storage_image_read_without_format: options.allow_storage_image_read_without_format,
        matrix_tier,
        module: ctx.module,
        module_info,
    })
}

/// Backing storage classification for a pointer value in `air2naga`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum PtrBase {
    Storage {
        global: naga::Handle<naga::GlobalVariable>,
        atomic: bool,
        read_only: bool,
        elem: StorageElemKind,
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
    LocalArg {
        arg_expr: naga::Handle<naga::Expression>,
        num_words: u32,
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
        flip_var: naga::Handle<naga::LocalVariable>,
    },
    FuncConst(u32),
    /// Buffer argument disabled by a `[[function_constant(P)]]` predicate evaluating to false.
    /// Speculatively hoisted loads return zero and stores are no-ops.
    DisabledFc,
    Null,
    /// Dynamically selected pointer whose runtime backing buffer is chosen
    /// from `LowerCtx::multi_ptr_sets[id]` by `PtrInfo::tag`.
    Multi(u32),
}

pub(crate) type ByteOffset = air2_lower::ByteOffset<naga::Handle<naga::Expression>>;
pub(crate) type PtrInfo = air2_lower::PtrInfo<PtrBase, naga::Handle<naga::Expression>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MmaScratchMode {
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
pub(super) struct PtrPhiVar {
    base: PtrBase,
    offset_var: naga::Handle<naga::LocalVariable>,
    /// Companion `u32` tag local variable when `base` is `PtrBase::Multi(_)`.
    tag_var: Option<naga::Handle<naga::LocalVariable>>,
    /// True when statically proven 4-byte aligned (`offset_var` stores u32 word offsets).
    word_aligned: bool,
    /// Statically proven constant byte offset across all incoming/spilled definitions, if any.
    const_offset: Option<i64>,
}

pub(crate) struct LowerCtx<'a> {
    pub(crate) air: &'a AirModule,
    pub(crate) func: &'a AirFunction,
    pub(crate) helpers: &'a BTreeMap<usize, AirFunction>,
    pub(crate) entry_meta: &'a ShaderEntryMeta,
    pub(crate) fc_map: &'a BTreeMap<ValueId, FuncConstMeta>,
    pub(crate) options: &'a CompileOptions,

    pub(crate) module: naga::Module,
    pub(crate) naga_fn: naga::Function,
    pub(crate) entry_point_name: String,
    pub(crate) used_capabilities: naga::valid::Capabilities,
    pub(crate) binding_infos: Vec<BufferBindingInfo>,
    pub(crate) tg_slots: Vec<LirTgSlot>,
    pub(crate) immediate_buffer: Option<ImmediateBufferInfo>,
    immediate_candidates: HashMap<ValueId, u32>,
    storage_elem_kinds: HashMap<ValueId, StorageElemKind>,
    pub(crate) graphics: GraphicsReflection,
    pub(crate) stage_return_plan: Option<StageReturnPlan>,
    pub(crate) helper_ret_naga_ty: Option<(TypeId, naga::Handle<naga::Type>)>,
    is_helper_fn: bool,
    emitted_helpers: HashMap<HelperKey, naga::Handle<naga::Function>>,
    helper_seq: usize,
    pub(crate) signed_stage_in_args: BTreeSet<ValueId>,
    pub(crate) bool_stage_in_args: BTreeSet<ValueId>,
    pub(crate) half_stage_in_args: BTreeSet<ValueId>,
    pub(crate) pending_color_inputs: Vec<PendingColorInput>,
    pub(crate) constexpr_sampler_states: HashMap<naga::Handle<naga::GlobalVariable>, ConstexprSamplerState>,
    pub(crate) used_fc_ids: BTreeSet<u32>,

    // Cached common Naga types.
    pub(crate) ty_u32: naga::Handle<naga::Type>,
    pub(crate) ty_f32: naga::Handle<naga::Type>,
    pub(crate) ty_bool: naga::Handle<naga::Type>,
    pub(crate) ty_vec3_u32: naga::Handle<naga::Type>,
    pub(crate) ty_vec2_f32: naga::Handle<naga::Type>,
    pub(crate) ty_arr_u32_dyn: naga::Handle<naga::Type>,
    pub(crate) ty_arr_atomic_u32_dyn: naga::Handle<naga::Type>,
    ty_u64: Option<naga::Handle<naga::Type>>,
    ty_f16: Option<naga::Handle<naga::Type>>,
    ty_vec2_f16: Option<naga::Handle<naga::Type>>,
    ty_vec2_u32: Option<naga::Handle<naga::Type>>,
    ty_arr_vec2_u32_dyn: Option<naga::Handle<naga::Type>>,
    ty_arr_vec4_u32_dyn: Option<naga::Handle<naga::Type>>,
    ty_arr_f16_dyn: Option<naga::Handle<naga::Type>>,

    // Type lowering cache (AirType TypeId -> Naga Type Handle for non-pointer value types).
    type_cache: HashMap<TypeId, naga::Handle<naga::Type>>,
    naga_size_cache: HashMap<naga::Handle<naga::Type>, (u32, u32)>,

    // Pointer provenance for globals, args, allocas, GEPs, bitcasts, and pointer-typed allocas.
    pub(crate) ptr_bases: HashMap<ValueId, PtrBase>,
    pub(crate) ptr_info: HashMap<ValueId, PtrInfo>,
    /// Interned candidate base sets for `PtrBase::Multi(id)` (canonically sorted, >= 2 entries).
    pub(crate) multi_ptr_sets: Vec<Vec<PtrBase>>,
    pub(crate) multi_ptr_intern: HashMap<Vec<PtrBase>, u32>,
    ptr_phi_vars: HashMap<ValueId, PtrPhiVar>,
    /// Pointer ValueIds statically proven to be 4-byte aligned at every execution.
    ptr_align4: BTreeSet<ValueId>,
    /// Pointer ValueIds with at least one statically known non-4B-aligned constant offset.
    ptr_misaligned4: BTreeSet<ValueId>,
    /// Tracked committed intersection results from `@air.intersect.*` calls.
    pub(crate) ray_intersect_results: HashMap<ValueId, crate::raytracing::RayIntersectResult>,
    /// Keyed by `(local_var, const_byte_offset)` (None = dynamic offset slot).
    alloca_stored_ptr_base: HashMap<(naga::Handle<naga::LocalVariable>, Option<u32>), PtrBase>,
    /// Constant byte offsets of pointers stored into `(local_var, const_byte_offset)` slots.
    alloca_stored_ptr_off: HashMap<(naga::Handle<naga::LocalVariable>, u32), ConstOffset>,
    /// Allocas with dynamic-offset writes, escaping calls, or multi-origin writes whose stored
    /// pointer offsets cannot be treated as statically constant.
    alloca_clobbered_locals: BTreeSet<naga::Handle<naga::LocalVariable>>,
    /// Allocas that receive at least one dynamic-offset pointer load or store (must unify all slot tags).
    alloca_dyn_ptr_accesses: BTreeSet<naga::Handle<naga::LocalVariable>>,
    /// Static pointer provenance for fields of pointer-bearing aggregates (`InsertValue`/`ExtractValue`).
    agg_ptr_bases: HashMap<(ValueId, Vec<u32>), PtrBase>,

    // Function constant Naga expressions (in `naga_fn.expressions` or `module.overrides`).
    fc_overrides: HashMap<u32, naga::Handle<naga::Override>>,

    // Entry point builtin argument handles.
    pub(crate) builtin_args: HashMap<AirBuiltin, naga::Handle<naga::Expression>>,
    pub(crate) arg_values: HashMap<ValueId, naga::Handle<naga::Expression>>,
    pub(crate) arg_i64_hi: HashMap<ValueId, naga::Handle<naga::Expression>>,

    // Runtime helper local for materializing non-finite float bitcasts (WebGPU spec compliance).
    nonfinite_tmp_var: Option<naga::Handle<naga::LocalVariable>>,

    // SSA & spill management.
    spill_vars: HashMap<ValueId, naga::Handle<naga::LocalVariable>>,
    /// Companion upper-32-bit spill variables for cross-block / PHI `i64` values that may
    /// hold non-zero bits in `[32..63]` (e.g. `air.simd_ballot.i64`, 64-bit shifts, bitcasts).
    i64_hi_spill_vars: HashMap<ValueId, naga::Handle<naga::LocalVariable>>,
    /// `AirType::Int(64)` SSA values in the current function that may carry non-zero upper 32 bits.
    i64_needs_hi: BTreeSet<ValueId>,
    /// `AirType::Int(64)` SSA values in the current function whose upper 32 bits are provably zero.
    i64_zero_hi_vals: BTreeSet<ValueId>,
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
    /// Lexical upper-32-bit expression scope stack for `AirType::Int(64)` values.
    i64_hi_scope_stack: Vec<HashMap<ValueId, naga::Handle<naga::Expression>>>,
    /// Pointer offset expressions cached per lexical scope.
    ptr_scope_stack: Vec<HashMap<ValueId, PtrInfo>>,
    /// Lexical runtime `PtrInfo` for fields of pointer-bearing aggregates.
    agg_ptr_scope_stack: Vec<HashMap<(ValueId, Vec<u32>), PtrInfo>>,

    /// Set of values defined in a block and read in another block (or PHI).
    cross_block_vals: BTreeSet<ValueId>,
    /// Whether we are currently inside a StateMachine (forces spilling & rejects barriers).
    in_state_machine: bool,

    /// True if the kernel references any `air.simdgroup_matrix_8x8_*` intrinsic.
    has_simdgroup_matrix: bool,
    /// True when static-workgroup `simdgroup_matrix` lowering uses the fast
    /// `local_invocation_index`-indexed `_air2_mma_scratch` workgroup scratchpad.
    use_fast_mma_scratchpad: bool,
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
    /// Lazily allocated high-word workgroup scratchpad (`wg_total` u32 words) paired with
    /// `sg_emul_var` when emulating 64-bit integer subgroup collectives.
    sg_emul_hi_var: Option<naga::Handle<naga::GlobalVariable>>,
    /// Active non-uniform predicate when emitting a barrier-aware predicated region.
    active_pred: Option<naga::Handle<naga::Expression>>,
    /// Map from AIR instruction result ValueId to its defining `(block_idx, inst_idx)`.
    pub(crate) val_def_inst: HashMap<ValueId, (BlockId, usize)>,

    total_alloca_bytes: u32,
    total_workgroup_bytes: u32,
    total_const_global_words: usize,
    /// True when the shader declares at least one user `addrspace(3)` workgroup buffer or global.
    has_user_workgroup_mem: bool,
}

impl<'a> LowerCtx<'a> {
    pub(super) fn new(
        air: &'a AirModule,
        func: &'a AirFunction,
        helpers: &'a BTreeMap<usize, AirFunction>,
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
        let mut has_i64_emul_subgroup_calls = false;
        let mut has_barriers = false;
        let mut val_def_inst = HashMap::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let Some(res) = inst.result_id() {
                    val_def_inst.insert(res, (bi, ii));
                }
                if let AirInst::Call { callee, ty, .. } = inst {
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
                            if !baseline
                                && options.has_int64
                                && !options.has_subgroup_extended_types
                                && cname.starts_with("air.simd_")
                            {
                                let is_i64_ret = match air.get_type(*ty) {
                                    Ok(AirType::Int(64)) => true,
                                    Ok(AirType::Vector { elem, .. }) => {
                                        matches!(air.get_type(*elem), Ok(AirType::Int(64)))
                                    }
                                    _ => false,
                                };
                                let stem = cname.strip_prefix("air.simd_").unwrap_or("");
                                let base = stem.split('.').next().unwrap_or("");
                                if is_i64_ret
                                    && matches!(
                                        base,
                                        "sum"
                                            | "product"
                                            | "min"
                                            | "max"
                                            | "prefix_inclusive_sum"
                                            | "prefix_exclusive_sum"
                                            | "prefix_inclusive_product"
                                            | "prefix_exclusive_product"
                                    )
                                {
                                    has_i64_emul_subgroup_calls = true;
                                }
                            }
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
        let has_emulated_subgroups = (baseline && has_subgroup_calls) || has_i64_emul_subgroup_calls;
        if entry_meta.stage == ShaderStageKind::Compute && options.max_workgroup_invocations > 0 {
            let wg_total = options.workgroup_size[0]
                .saturating_mul(options.workgroup_size[1])
                .saturating_mul(options.workgroup_size[2]);
            if wg_total > options.max_workgroup_invocations {
                return Err(Air2Refusal::new(
                    RefusalReason::WorkgroupLimitExceeded,
                    &func.name,
                    format!(
                        "workgroup invocations {wg_total} ({}x{}x{}) exceed target limit {}",
                        options.workgroup_size[0],
                        options.workgroup_size[1],
                        options.workgroup_size[2],
                        options.max_workgroup_invocations
                    ),
                )
                .with_capability("maxComputeWorkGroupInvocations")
                .into_error());
            }
        }
        if entry_meta.stage != ShaderStageKind::Compute && has_emulated_subgroups {
            let (reason, detail) = if baseline && has_subgroup_calls {
                (
                    RefusalReason::MissingSubgroupOps,
                    "subgroup/quadgroup operations in non-compute shader cannot be emulated with workgroup shared memory",
                )
            } else {
                (
                    RefusalReason::MissingSubgroupExtendedTypes,
                    "64-bit subgroup collectives in non-compute shader require shaderSubgroupExtendedTypes",
                )
            };
            return Err(Air2Refusal::new(reason, &func.name, detail).into_error());
        }
        if has_emulated_subgroups || has_simdgroup_matrix {
            // Emulated Baseline subgroup ops and scratchpad/staging MMA emit `workgroupBarrier()`,
            // so early non-uniform grid bounds returns must be suppressed just like explicit barriers.
            has_barriers = true;
        }
        let arg_base = func.arg_value_base;
        let arg_end = arg_base + func.param_tys.len();
        let mut ref_arg_ids = BTreeSet::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                inst.for_each_operand(&mut |v| {
                    if v >= arg_base && v < arg_end {
                        ref_arg_ids.insert(v);
                    }
                });
            }
        }
        let has_subgroup_builtins = !baseline
            && entry_meta.args.iter().enumerate().any(|(i, a)| {
                ref_arg_ids.contains(&(arg_base + i))
                    && matches!(a, ShaderArgKind::Builtin(b) if b.is_subgroup())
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
            helpers,
            entry_meta,
            fc_map,
            options,
            module,
            naga_fn,
            entry_point_name: ep_name,
            used_capabilities: naga::valid::Capabilities::empty(),
            binding_infos: Vec::new(),
            tg_slots: Vec::new(),
            immediate_buffer: None,
            immediate_candidates: HashMap::new(),
            storage_elem_kinds: HashMap::new(),
            graphics: GraphicsReflection::default(),
            stage_return_plan: None,
            helper_ret_naga_ty: None,
            is_helper_fn: false,
            emitted_helpers: HashMap::new(),
            helper_seq: 0,
            signed_stage_in_args: BTreeSet::new(),
            bool_stage_in_args: BTreeSet::new(),
            half_stage_in_args: BTreeSet::new(),
            pending_color_inputs: Vec::new(),
            constexpr_sampler_states: HashMap::new(),
            used_fc_ids: BTreeSet::new(),
            ty_u32,
            ty_f32,
            ty_bool,
            ty_vec3_u32,
            ty_vec2_f32,
            ty_arr_u32_dyn,
            ty_arr_atomic_u32_dyn,
            ty_u64: None,
            ty_f16: None,
            ty_vec2_f16: None,
            ty_vec2_u32: None,
            ty_arr_vec2_u32_dyn: None,
            ty_arr_vec4_u32_dyn: None,
            ty_arr_f16_dyn: None,
            type_cache: HashMap::new(),
            naga_size_cache: HashMap::new(),
            ptr_bases: HashMap::new(),
            ptr_info: HashMap::new(),
            multi_ptr_sets: Vec::new(),
            multi_ptr_intern: HashMap::new(),
            ptr_phi_vars: HashMap::new(),
            ptr_align4: BTreeSet::new(),
            ptr_misaligned4: BTreeSet::new(),
            ray_intersect_results: HashMap::new(),
            alloca_stored_ptr_base: HashMap::new(),
            alloca_stored_ptr_off: HashMap::new(),
            alloca_clobbered_locals: BTreeSet::new(),
            alloca_dyn_ptr_accesses: BTreeSet::new(),
            agg_ptr_bases: HashMap::new(),
            fc_overrides: HashMap::new(),
            builtin_args: HashMap::new(),
            arg_values: HashMap::new(),
            arg_i64_hi: HashMap::new(),
            nonfinite_tmp_var: None,
            spill_vars: HashMap::new(),
            i64_hi_spill_vars: HashMap::new(),
            i64_needs_hi: BTreeSet::new(),
            i64_zero_hi_vals: BTreeSet::new(),
            const_spill_vals: HashMap::new(),
            loop_header_blocks: BTreeSet::new(),
            cur_block: 0,
            block_phis: BTreeMap::new(),
            scope_stack: vec![HashMap::new()],
            i64_hi_scope_stack: vec![HashMap::new()],
            ptr_scope_stack: vec![HashMap::new()],
            agg_ptr_scope_stack: vec![HashMap::new()],
            cross_block_vals: BTreeSet::new(),
            in_state_machine: false,
            has_simdgroup_matrix,
            use_fast_mma_scratchpad: false,
            has_barriers,
            will_use_subgroups,
            has_emulated_subgroups,
            flatten_workgroup_1d,
            mma_scratch_var: None,
            mma_slot_var: None,
            mma_acc_var: None,
            sgm_stage_var: None,
            sg_emul_var: None,
            sg_emul_hi_var: None,
            active_pred: None,
            val_def_inst,
            total_alloca_bytes: 0,
            total_workgroup_bytes: 0,
            total_const_global_words: 0,
            has_user_workgroup_mem: false,
        })
    }

    pub(super) fn emitted_workgroup_size(&self) -> [u32; 3] {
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

    #[inline]
    pub(crate) fn use_native_i64(&self) -> bool {
        self.options.has_int64
    }

    #[inline]
    pub(crate) fn use_native_f16(&self) -> bool {
        self.options.has_float16
    }

    pub(crate) fn ensure_ty_u64(&mut self) -> naga::Handle<naga::Type> {
        self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
        if let Some(h) = self.ty_u64 {
            return h;
        }
        let h = add_type(&mut self.module, naga::TypeInner::Scalar(naga::Scalar::U64), None);
        self.ty_u64 = Some(h);
        h
    }

    pub(crate) fn ensure_ty_f16(&mut self) -> naga::Handle<naga::Type> {
        self.used_capabilities |= naga::valid::Capabilities::SHADER_FLOAT16;
        if let Some(h) = self.ty_f16 {
            return h;
        }
        let h = add_type(&mut self.module, naga::TypeInner::Scalar(naga::Scalar::F16), None);
        self.ty_f16 = Some(h);
        h
    }

    pub(crate) fn ensure_ty_vec2_f16(&mut self) -> naga::Handle<naga::Type> {
        self.used_capabilities |= naga::valid::Capabilities::SHADER_FLOAT16;
        if let Some(h) = self.ty_vec2_f16 {
            return h;
        }
        let h = add_type(
            &mut self.module,
            naga::TypeInner::Vector {
                size: naga::VectorSize::Bi,
                scalar: naga::Scalar::F16,
            },
            None,
        );
        self.ty_vec2_f16 = Some(h);
        h
    }

    pub(crate) fn ensure_ty_vec2_u32(&mut self) -> naga::Handle<naga::Type> {
        if let Some(h) = self.ty_vec2_u32 {
            return h;
        }
        let h = add_type(
            &mut self.module,
            naga::TypeInner::Vector {
                size: naga::VectorSize::Bi,
                scalar: naga::Scalar::U32,
            },
            None,
        );
        self.ty_vec2_u32 = Some(h);
        h
    }

    pub(crate) fn ensure_ty_arr_vec2_u32_dyn(&mut self) -> naga::Handle<naga::Type> {
        if let Some(h) = self.ty_arr_vec2_u32_dyn {
            return h;
        }
        let base = self.ensure_ty_vec2_u32();
        let h = add_type(
            &mut self.module,
            naga::TypeInner::Array {
                base,
                size: naga::ArraySize::Dynamic,
                stride: 8,
            },
            None,
        );
        self.ty_arr_vec2_u32_dyn = Some(h);
        h
    }

    pub(crate) fn ensure_ty_arr_vec4_u32_dyn(&mut self) -> naga::Handle<naga::Type> {
        if let Some(h) = self.ty_arr_vec4_u32_dyn {
            return h;
        }
        let base = add_type(
            &mut self.module,
            naga::TypeInner::Vector {
                size: naga::VectorSize::Quad,
                scalar: naga::Scalar::U32,
            },
            None,
        );
        let h = add_type(
            &mut self.module,
            naga::TypeInner::Array {
                base,
                size: naga::ArraySize::Dynamic,
                stride: 16,
            },
            None,
        );
        self.ty_arr_vec4_u32_dyn = Some(h);
        h
    }

    pub(crate) fn ensure_ty_arr_f16_dyn(&mut self) -> naga::Handle<naga::Type> {
        let base = self.ensure_ty_f16();
        if let Some(h) = self.ty_arr_f16_dyn {
            return h;
        }
        let h = add_type(
            &mut self.module,
            naga::TypeInner::Array {
                base,
                size: naga::ArraySize::Dynamic,
                stride: 2,
            },
            None,
        );
        self.ty_arr_f16_dyn = Some(h);
        h
    }

    pub(super) fn build_module(&mut self) -> Result<(), AirError> {
        // 0. Static 4-byte pointer alignment analysis (enables word-offset pointer PHIs,
        // aligned 32-bit `llvm.memcpy`/`memset`/`memmove` copies, coalesced sub-word vector
        // loads/stores, and avoids unnecessary `array<atomic<u32>>` workgroup/storage tiles).
        (self.ptr_align4, self.ptr_misaligned4) = self.compute_ptr_align4();

        // 1. Pre-scan pointer origins to detect which buffers / workgroup vars / textures / samplers are used.
        let mem_usage = self.prescan_memory_usage();
        self.immediate_candidates = self.analyze_immediate_candidates(&mem_usage);
        self.storage_elem_kinds = self.analyze_storage_elem_kinds(&mem_usage);
        self.tg_slots = air2_lower::inspect_dynamic_tg_slots(
            self.air,
            self.func,
            self.helpers,
            self.entry_meta,
            self.fc_map,
            &self.options.to_air_lower_options(),
            &mem_usage,
        )?;
        let gscan = self.prescan_graphics_resources();

        // 1b. Decide once whether static-workgroup MMA will use `_air2_mma_scratch`
        // so builtin lowering (`SubgroupId`/`SubgroupLocalInvocationId`/`SubgroupSize`/
        // `NumSubgroups`) and MMA load/store/multiply agree unconditionally.
        self.use_fast_mma_scratchpad = self.compute_use_fast_mma_scratchpad();

        // 2. Declare storage buffers, dynamic threadgroup buffers, textures, samplers, stage inputs, and builtins.
        self.setup_shader_args(&mem_usage, &gscan)?;

        // 2b. Declare stage outputs (VertexOutput / FragmentOutput / direct return).
        self.setup_stage_outputs()?;

        // 3. Declare module globals (workgroup shared memory, function constants, constant LUTs).
        self.setup_module_globals(&mem_usage)?;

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
        if reroll::reroll_chained_helper_calls(
            &mut self.module,
            &mut self.naga_fn,
            self.ty_u32,
        ) {
            crate::opt::optimize_function(&self.module, &mut self.naga_fn, opt_passes);
        }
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
    pub(super) fn compact_unused_local_vars(&mut self) {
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

}
