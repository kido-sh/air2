// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Apple AIR vertex, fragment, and texture/sampler metadata parser.
//!
//! Parses `!air.vertex`, `!air.fragment`, `!air.kernel`, and `!air.sampler_states`
//! metadata emitted by Apple's Metal compiler (`air64`) into structured stage I/O
//! and resource descriptors shared across `air2-naga`, `air2-capi`, and `air2-cli`.

use crate::air_ir::{
    parse_builtin_tag, AirBuiltin, AirConst, AirFunction, AirModule, AirType, AirValue,
    AirValueKind, KernelArgMeta, MdId, ValueId,
};
use crate::error::AirError;
use crate::metallib::{METALLIB_FN_COMPUTE, METALLIB_FN_FRAGMENT, METALLIB_FN_VERTEX};
use crate::refusal::{
    is_tile_or_imageblock_metadata, Air2Refusal, RefusalReason, AIR_ADDR_SPACE_IMAGEBLOCK,
};

/// Shader execution stage represented in Apple AIR metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderStageKind {
    Compute,
    Vertex,
    Fragment,
}

impl ShaderStageKind {
    pub fn from_fn_type(fn_type: u8) -> Option<Self> {
        match fn_type {
            METALLIB_FN_VERTEX => Some(Self::Vertex),
            METALLIB_FN_FRAGMENT => Some(Self::Fragment),
            METALLIB_FN_COMPUTE => Some(Self::Compute),
            _ => None,
        }
    }

    pub fn to_fn_type(self) -> u8 {
        match self {
            Self::Vertex => METALLIB_FN_VERTEX,
            Self::Fragment => METALLIB_FN_FRAGMENT,
            Self::Compute => METALLIB_FN_COMPUTE,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vertex => "vertex",
            Self::Fragment => "fragment",
            Self::Compute => "compute",
        }
    }

    /// Default graphics bind group / Vulkan descriptor set index for this stage.
    /// Compute & Vertex use group 0; Fragment uses group 1.
    pub fn default_bind_group(self) -> u32 {
        match self {
            Self::Compute | Self::Vertex => 0,
            Self::Fragment => 1,
        }
    }
}

/// Texture dimensionality parsed from Metal `air.arg_type_name`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureDim {
    D1,
    D1Array,
    D2,
    D2Array,
    D2Ms,
    D3,
    Cube,
    CubeArray,
}

/// Texture sample scalar kind parsed from Metal `air.arg_type_name`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureSampleKind {
    Float,
    Half,
    Sint,
    Uint,
    Depth,
}

/// Texture access qualifier parsed from AIR metadata tags and `air.arg_type_name`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureAccess {
    Sample,
    Read,
    Write,
    ReadWrite,
}

/// Parsed `air.texture` argument descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureArgMeta {
    pub slot: u32,
    pub dim: TextureDim,
    pub sample_kind: TextureSampleKind,
    pub access: TextureAccess,
    pub arg_type_name: String,
    pub arg_name: String,
    pub fc_predicate_global: Option<ValueId>,
}

/// Parsed `air.sampler` argument descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SamplerArgMeta {
    pub slot: u32,
    pub arg_name: String,
    pub fc_predicate_global: Option<ValueId>,
}

/// Parsed `air.instance_acceleration_structure` or `air.primitive_acceleration_structure` argument descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccelStructArgMeta {
    pub slot: u32,
    pub is_instance: bool,
    pub arg_name: String,
    pub fc_predicate_global: Option<ValueId>,
}

/// Inter-stage varying interpolation qualifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InterpolationMode {
    Perspective,
    Linear,
    Flat,
}

/// Inter-stage varying sampling point qualifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SamplingMode {
    Center,
    Centroid,
    Sample,
}

/// Parsed `air.vertex_input` (`[[attribute(i)]]`) argument descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VertexInputMeta {
    pub location: u32,
    pub arg_type_name: String,
    pub arg_name: String,
}

/// Parsed `air.vertex_output` / `air.fragment_input` inter-stage varying descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VaryingMeta {
    pub user_tag: String,
    pub arg_name: String,
    pub arg_type_name: String,
    pub explicit_location: Option<u32>,
    pub interpolation: InterpolationMode,
    pub sampling: SamplingMode,
    pub unused: bool,
}

/// Classification of a vertex or fragment stage output field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StageOutputKind {
    Position,
    PointSize,
    Layer,
    ClipDistance {
        count: u32,
    },
    VertexVarying(VaryingMeta),
    RenderTarget {
        index: u32,
        dual_source_index: u32,
        arg_type_name: String,
        arg_name: String,
    },
    FragDepth,
    FragStencil,
    Other(String),
}

/// Metadata for one output field of a vertex or fragment entry point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageOutputMeta {
    pub field_index: usize,
    pub kind: StageOutputKind,
    pub fc_predicate_global: Option<ValueId>,
}

/// Unified argument classification across Compute, Vertex, and Fragment shaders.
#[derive(Debug, Clone)]
pub enum ShaderArgKind {
    Buffer(KernelArgMeta),
    Texture(TextureArgMeta),
    Sampler(SamplerArgMeta),
    AccelerationStructure(AccelStructArgMeta),
    VertexInput(VertexInputMeta),
    FragmentInput(VaryingMeta),
    Builtin(AirBuiltin),
    RenderTargetInput {
        index: u32,
        arg_type_name: String,
        arg_name: String,
    },
    Unused,
}

/// Texture coordinate addressing mode decoded from an AIR `constexpr sampler`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SamplerAddressMode {
    ClampToBorder,
    ClampToEdge,
    Repeat,
    MirroredRepeat,
}

/// Border color decoded from an AIR `constexpr sampler`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SamplerBorderColor {
    TransparentBlack,
    OpaqueBlack,
    OpaqueWhite,
}

/// Mipmap filter mode decoded from an AIR `constexpr sampler`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SamplerMipFilter {
    None,
    Nearest,
    Linear,
}

/// Decoded addressing, filtering, and coordinate settings from an AIR `__air_sampler_state` word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConstexprSamplerState {
    pub address: [SamplerAddressMode; 3],
    pub mip_filter: SamplerMipFilter,
    pub pixel_coords: bool,
    pub border_color: SamplerBorderColor,
}

const AIR_SAMP_ADDR_MASK: u64 = 0x7;
const AIR_SAMP_T_SHIFT: u32 = 3;
const AIR_SAMP_R_SHIFT: u32 = 6;
const AIR_SAMP_MIP_SHIFT: u32 = 13;
const AIR_SAMP_MIP_MASK: u64 = 0x3;
const AIR_SAMP_PIXEL_BIT: u64 = 1 << 15;
const AIR_SAMP_BORDER_SHIFT: u32 = 56;
const AIR_SAMP_BORDER_MASK: u64 = 0x3;

impl Default for ConstexprSamplerState {
    fn default() -> Self {
        Self {
            address: [
                SamplerAddressMode::ClampToEdge,
                SamplerAddressMode::ClampToEdge,
                SamplerAddressMode::ClampToEdge,
            ],
            mip_filter: SamplerMipFilter::None,
            pixel_coords: false,
            border_color: SamplerBorderColor::TransparentBlack,
        }
    }
}

impl ConstexprSamplerState {
    /// Decode the first 64-bit word of an Apple AIR `__air_sampler_state` constant.
    pub fn decode_air_word(w0: u64) -> Self {
        let decode_addr = |bits: u64| match bits & AIR_SAMP_ADDR_MASK {
            0 => SamplerAddressMode::ClampToBorder,
            1 => SamplerAddressMode::ClampToEdge,
            2 => SamplerAddressMode::Repeat,
            3 => SamplerAddressMode::MirroredRepeat,
            _ => SamplerAddressMode::ClampToEdge,
        };
        let mip_filter = match (w0 >> AIR_SAMP_MIP_SHIFT) & AIR_SAMP_MIP_MASK {
            1 => SamplerMipFilter::Nearest,
            2 => SamplerMipFilter::Linear,
            _ => SamplerMipFilter::None,
        };
        let border_color = match (w0 >> AIR_SAMP_BORDER_SHIFT) & AIR_SAMP_BORDER_MASK {
            1 => SamplerBorderColor::OpaqueBlack,
            2 => SamplerBorderColor::OpaqueWhite,
            _ => SamplerBorderColor::TransparentBlack,
        };
        Self {
            address: [
                decode_addr(w0),
                decode_addr(w0 >> AIR_SAMP_T_SHIFT),
                decode_addr(w0 >> AIR_SAMP_R_SHIFT),
            ],
            mip_filter,
            pixel_coords: (w0 & AIR_SAMP_PIXEL_BIT) != 0,
            border_color,
        }
    }
}

/// Module-level `constexpr sampler` global declared in `!air.sampler_states`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConstexprSamplerMeta {
    pub global_val_id: ValueId,
    pub name: String,
    pub state: Option<ConstexprSamplerState>,
}

/// Full parsed entry point metadata from `!air.kernel`, `!air.vertex`, or `!air.fragment`.
#[derive(Debug, Clone)]
pub struct ShaderEntryMeta {
    pub fn_idx: usize,
    pub stage: ShaderStageKind,
    pub args: Vec<ShaderArgKind>,
    pub outputs: Vec<StageOutputMeta>,
    pub early_fragment_tests: bool,
    pub constexpr_samplers: Vec<ConstexprSamplerMeta>,
}

/// Detect the stage of a named entry point in an [`AirModule`] if present in
/// `!air.vertex`, `!air.fragment`, or `!air.kernel`.
pub fn detect_air_entry_stage(air: &AirModule, name: &str) -> Option<ShaderStageKind> {
    for (md_key, stage) in [
        ("air.vertex", ShaderStageKind::Vertex),
        ("air.fragment", ShaderStageKind::Fragment),
        ("air.kernel", ShaderStageKind::Compute),
    ] {
        if find_entry_md_in_list(air, md_key, name).is_some() {
            return Some(stage);
        }
    }
    None
}

/// Parse a named Compute, Vertex, or Fragment shader entry point from an [`AirModule`].
pub fn parse_air_entry(
    air: &AirModule,
    name: &str,
    stage_hint: Option<ShaderStageKind>,
) -> Result<ShaderEntryMeta, AirError> {
    let search_order: &[(&str, ShaderStageKind)] = match stage_hint {
        Some(ShaderStageKind::Vertex) => &[("air.vertex", ShaderStageKind::Vertex)],
        Some(ShaderStageKind::Fragment) => &[("air.fragment", ShaderStageKind::Fragment)],
        Some(ShaderStageKind::Compute) => &[("air.kernel", ShaderStageKind::Compute)],
        None => &[
            ("air.kernel", ShaderStageKind::Compute),
            ("air.vertex", ShaderStageKind::Vertex),
            ("air.fragment", ShaderStageKind::Fragment),
        ],
    };

    let mut found: Option<(usize, ShaderStageKind, Vec<Option<MdId>>)> = None;
    for &(md_key, stage) in search_order {
        if let Some((fn_idx, ops)) = find_entry_md_in_list(air, md_key, name) {
            found = Some((fn_idx, stage, ops));
            break;
        }
    }

    if found.is_none() && find_entry_md_in_list(air, "air.tile", name).is_some() {
        return Err(Air2Refusal::new(
            RefusalReason::UnsupportedTileImageblock,
            name,
            "Metal !air.tile shader entry points have no Vulkan/WebGPU lowering",
        )
        .into_error());
    }

    let (fn_idx, stage, entry_ops) = found.ok_or_else(|| {
        let label = stage_hint.map_or("shader", ShaderStageKind::as_str);
        AirError::Lower(format!(
            "{label} entry '{name}' not found in !air.kernel / !air.vertex / !air.fragment metadata"
        ))
    })?;

    let func = &air.functions[fn_idx];
    let outputs = parse_stage_outputs(air, func, stage, &entry_ops)?;
    let args = parse_stage_inputs(air, func, stage, &entry_ops)?;
    let early_fragment_tests = entry_ops
        .iter()
        .skip(3)
        .flatten()
        .any(|&id| air.md_str(id) == Some("early_fragment_tests"));
    let constexpr_samplers = parse_constexpr_samplers(air);

    Ok(ShaderEntryMeta {
        fn_idx,
        stage,
        args,
        outputs,
        early_fragment_tests,
        constexpr_samplers,
    })
}

fn find_entry_md_in_list(
    air: &AirModule,
    md_key: &str,
    name: &str,
) -> Option<(usize, Vec<Option<MdId>>)> {
    let list = air.named_metadata.get(md_key)?;
    for &entry_md_id in list {
        let ops = air.md_node(entry_md_id)?;
        let fn_md_id = (*ops.first()?)?;
        let fn_val_id = air.md_value_id(fn_md_id)?;
        let AirValue {
            kind: AirValueKind::Function(fn_idx),
            ..
        } = air.module_values.get(fn_val_id)?
        else {
            continue;
        };
        if air.functions[*fn_idx].name == name {
            return Some((*fn_idx, ops.to_vec()));
        }
    }
    None
}

fn parse_fc_predicate(
    air: &AirModule,
    entry: &[Option<MdId>],
    idx: usize,
) -> (Option<ValueId>, Option<String>, usize) {
    if let Some("air.function_constant") = entry.get(idx).and_then(|o| *o).and_then(|id| air.md_str(id)) {
        let mut gv = None;
        let mut pname = None;
        if let Some(pred_md) = entry.get(idx + 1).and_then(|o| *o) {
            if let Some(pred_ops) = air.md_node(pred_md) {
                gv = pred_ops
                    .first()
                    .and_then(|o| *o)
                    .and_then(|id| air.md_value_id(id));
                pname = pred_ops
                    .get(2)
                    .and_then(|o| *o)
                    .and_then(|id| air.md_str(id))
                    .map(str::to_string);
            }
        }
        return (gv, pname, idx + 2);
    }
    (None, None, idx)
}

fn parse_stage_outputs(
    air: &AirModule,
    func: &AirFunction,
    stage: ShaderStageKind,
    entry_ops: &[Option<MdId>],
) -> Result<Vec<StageOutputMeta>, AirError> {
    if stage == ShaderStageKind::Compute {
        return Ok(Vec::new());
    }

    let mut out = Vec::new();
    let mut next_rt_idx = 0u32;

    if let Some(outputs_md_id) = entry_ops.get(1).and_then(|o| *o) {
        if let Some(items) = air.md_node(outputs_md_id) {
            for (field_index, item_opt) in items.iter().enumerate() {
                let Some(item_id) = *item_opt else { continue };
                let Some(entry) = air.md_node(item_id) else {
                    continue;
                };
                if entry.is_empty() {
                    continue;
                }
                let (fc_pred, _, tag_idx) = parse_fc_predicate(air, entry, 0);
                let Some(tag) = entry.get(tag_idx).and_then(|o| *o).and_then(|id| air.md_str(id))
                else {
                    continue;
                };

                let kind = match tag {
                    "air.position" => StageOutputKind::Position,
                    "air.point_size" => StageOutputKind::PointSize,
                    "air.render_target_array_index" => StageOutputKind::Layer,
                    "air.clip_distance" => {
                        let mut count = 1u32;
                        for j in (tag_idx + 1)..entry.len() {
                            if let Some("air.clip_distance_array_size") =
                                entry[j].and_then(|id| air.md_str(id))
                            {
                                if let Some(n) =
                                    entry.get(j + 1).and_then(|o| *o).and_then(|id| air.md_u32(id))
                                {
                                    count = n;
                                }
                            }
                        }
                        StageOutputKind::ClipDistance { count }
                    }
                    "air.depth" | "air.depth_output" => StageOutputKind::FragDepth,
                    "air.stencil" | "air.stencil_output" => StageOutputKind::FragStencil,
                    "air.vertex_output" => {
                        let varying = parse_varying_md(air, entry, tag_idx + 1);
                        StageOutputKind::VertexVarying(varying)
                    }
                    "air.render_target" => {
                        let rt_idx = entry
                            .get(tag_idx + 1)
                            .and_then(|o| *o)
                            .and_then(|id| air.md_u32(id))
                            .unwrap_or(next_rt_idx);
                        next_rt_idx = next_rt_idx.max(rt_idx + 1);
                        let dual_src = entry
                            .get(tag_idx + 2)
                            .and_then(|o| *o)
                            .and_then(|id| air.md_u32(id))
                            .unwrap_or(0);
                        let (arg_type_name, arg_name) =
                            extract_arg_type_and_name(air, entry, tag_idx + 1);
                        StageOutputKind::RenderTarget {
                            index: rt_idx,
                            dual_source_index: dual_src,
                            arg_type_name,
                            arg_name,
                        }
                    }
                    other if is_tile_or_imageblock_metadata(other) => {
                        return Err(Air2Refusal::new(
                            RefusalReason::UnsupportedTileImageblock,
                            &func.name,
                            format!("unsupported tile/imageblock stage output metadata '{other}'"),
                        )
                        .into_error());
                    }
                    other => StageOutputKind::Other(other.to_string()),
                };

                out.push(StageOutputMeta {
                    field_index,
                    kind,
                    fc_predicate_global: fc_pred,
                });
            }
        }
    }

    // Fallback: non-void fragment shader with empty output list defaults to color(0).
    if out.is_empty()
        && stage == ShaderStageKind::Fragment
        && !matches!(air.get_type(func.ret_ty), Ok(AirType::Void))
    {
        out.push(StageOutputMeta {
            field_index: 0,
            kind: StageOutputKind::RenderTarget {
                index: 0,
                dual_source_index: 0,
                arg_type_name: String::new(),
                arg_name: String::new(),
            },
            fc_predicate_global: None,
        });
    }

    Ok(out)
}

fn parse_stage_inputs(
    air: &AirModule,
    func: &AirFunction,
    _stage: ShaderStageKind,
    entry_ops: &[Option<MdId>],
) -> Result<Vec<ShaderArgKind>, AirError> {
    let n_args = func.param_tys.len();
    let mut args = vec![ShaderArgKind::Unused; n_args];
    let mut seen = vec![false; n_args];

    for (idx, &pty) in func.param_tys.iter().enumerate() {
        if let Ok(AirType::Pointer { addr_space, .. }) = air.get_type(pty) {
            if *addr_space == AIR_ADDR_SPACE_IMAGEBLOCK {
                return Err(Air2Refusal::new(
                    RefusalReason::UnsupportedTileImageblock,
                    &func.name,
                    format!(
                        "parameter {idx} uses threadgroup_imageblock address space {AIR_ADDR_SPACE_IMAGEBLOCK}"
                    ),
                )
                .into_error());
            }
        }
    }

    let Some(inputs_md_id) = entry_ops.get(2).and_then(|o| *o) else {
        return Ok(args);
    };
    let Some(inputs) = air.md_node(inputs_md_id) else {
        return Ok(args);
    };

    for item in inputs.iter().flatten() {
        let Some(entry) = air.md_node(*item) else {
            continue;
        };
        if entry.len() < 2 {
            continue;
        }
        let Some(aidx) = entry[0].and_then(|id| air.md_u32(id)) else {
            continue;
        };
        let aidx_u = aidx as usize;
        if aidx_u >= n_args {
            return Err(AirError::Lower(format!(
                "air shader arg index {aidx_u} out of bounds (len {n_args})"
            )));
        }
        if seen[aidx_u] {
            return Err(AirError::Lower(format!(
                "duplicate air shader arg metadata for index {aidx_u}"
            )));
        }
        seen[aidx_u] = true;

        let (fc_pred_gv, fc_pred_name, tag_idx) = parse_fc_predicate(air, entry, 1);
        let Some(tag) = entry.get(tag_idx).and_then(|o| *o).and_then(|id| air.md_str(id)) else {
            continue;
        };

        let parsed = match tag {
            "air.buffer" => {
                let mut km = KernelArgMeta {
                    is_buffer: true,
                    slot: 0,
                    addr_space: 0,
                    is_readonly: false,
                    is_writable: false,
                    buffer_size: None,
                    arg_type_size: None,
                    arg_type_align: None,
                    builtin: None,
                    fc_predicate_global: fc_pred_gv,
                    fc_predicate_name: fc_pred_name,
                };
                let mut has_explicit_addr_space = false;
                for j in (tag_idx + 1)..entry.len() {
                    let Some(key) = entry[j].and_then(|id| air.md_str(id)) else {
                        continue;
                    };
                    match key {
                        "air.location_index" => {
                            if let Some(v_md) = entry.get(j + 1).and_then(|o| *o) {
                                km.slot = resolve_location_index_md(air, v_md, 0)?;
                            }
                        }
                        "air.address_space" => {
                            if let Some(v_md) = entry.get(j + 1).and_then(|o| *o) {
                                km.addr_space = air.md_u32(v_md).ok_or_else(|| {
                                    AirError::Lower("invalid air.address_space".to_string())
                                })?;
                                has_explicit_addr_space = true;
                            }
                        }
                        "air.read" => km.is_readonly = true,
                        "air.write" | "air.read_write" => km.is_writable = true,
                        "air.buffer_size" => {
                            if let Some(v_md) = entry.get(j + 1).and_then(|o| *o) {
                                if let Some(sz) = air.md_u32(v_md) {
                                    km.buffer_size = Some(sz);
                                }
                            }
                        }
                        "air.arg_type_size" => {
                            if let Some(v_md) = entry.get(j + 1).and_then(|o| *o) {
                                if let Some(sz) = air.md_u32(v_md) {
                                    if sz > 0 {
                                        km.arg_type_size = Some(sz);
                                    }
                                }
                            }
                        }
                        "air.arg_type_align_size" => {
                            if let Some(v_md) = entry.get(j + 1).and_then(|o| *o) {
                                if let Some(al) = air.md_u32(v_md) {
                                    if al > 0 {
                                        km.arg_type_align = Some(al);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if !has_explicit_addr_space {
                    if let Ok(AirType::Pointer { addr_space, .. }) =
                        air.get_type(func.param_tys[aidx_u])
                    {
                        km.addr_space = *addr_space;
                    }
                }
                if km.addr_space == AIR_ADDR_SPACE_IMAGEBLOCK {
                    return Err(Air2Refusal::new(
                        RefusalReason::UnsupportedTileImageblock,
                        &func.name,
                        format!(
                            "parameter {aidx_u} uses threadgroup_imageblock address space {AIR_ADDR_SPACE_IMAGEBLOCK}"
                        ),
                    )
                    .into_error());
                }
                ShaderArgKind::Buffer(km)
            }
            "air.texture" => {
                let mut slot = 0u32;
                let mut dynamic_slot = false;
                let mut tag_access: Option<TextureAccess> = None;
                for j in (tag_idx + 1)..entry.len() {
                    let Some(key) = entry[j].and_then(|id| air.md_str(id)) else {
                        continue;
                    };
                    match key {
                        "air.location_index" => {
                            if let Some(v_md) = entry.get(j + 1).and_then(|o| *o) {
                                if let Some(s) = air.md_u32(v_md) {
                                    slot = s;
                                } else if is_fc_attr_global_md(air, v_md) {
                                    dynamic_slot = true;
                                } else {
                                    return Err(AirError::Lower(
                                        "invalid texture air.location_index".to_string(),
                                    ));
                                }
                            }
                        }
                        "air.sample" => tag_access = Some(TextureAccess::Sample),
                        "air.read" => tag_access = Some(TextureAccess::Read),
                        "air.write" => tag_access = Some(TextureAccess::Write),
                        "air.read_write" => tag_access = Some(TextureAccess::ReadWrite),
                        _ => {}
                    }
                }
                let (arg_type_name, arg_name) = extract_arg_type_and_name(air, entry, tag_idx + 1);
                let (dim, sample_kind, type_access) = parse_texture_type_name(&arg_type_name);
                let access = tag_access.or(type_access).unwrap_or(TextureAccess::Sample);
                if dynamic_slot {
                    // Mark with sentinel u32::MAX so a post-pass assigns the first unused slot.
                    slot = u32::MAX;
                }
                ShaderArgKind::Texture(TextureArgMeta {
                    slot,
                    dim,
                    sample_kind,
                    access,
                    arg_type_name,
                    arg_name,
                    fc_predicate_global: fc_pred_gv,
                })
            }
            "air.sampler" => {
                let mut slot = 0u32;
                let mut dynamic_slot = false;
                for j in (tag_idx + 1)..entry.len() {
                    if let Some("air.location_index") = entry[j].and_then(|id| air.md_str(id)) {
                        if let Some(v_md) = entry.get(j + 1).and_then(|o| *o) {
                            if let Some(s) = air.md_u32(v_md) {
                                slot = s;
                            } else if is_fc_attr_global_md(air, v_md) {
                                dynamic_slot = true;
                            } else {
                                return Err(AirError::Lower(
                                    "invalid sampler air.location_index".to_string(),
                                ));
                            }
                        }
                    }
                }
                if dynamic_slot {
                    slot = u32::MAX;
                }
                let (_, arg_name) = extract_arg_type_and_name(air, entry, tag_idx + 1);
                ShaderArgKind::Sampler(SamplerArgMeta {
                    slot,
                    arg_name,
                    fc_predicate_global: fc_pred_gv,
                })
            }
            "air.instance_acceleration_structure" | "air.primitive_acceleration_structure" => {
                let is_instance = tag == "air.instance_acceleration_structure";
                let mut slot = 0u32;
                for j in (tag_idx + 1)..entry.len() {
                    if let Some("air.location_index") = entry[j].and_then(|id| air.md_str(id)) {
                        if let Some(v_md) = entry.get(j + 1).and_then(|o| *o) {
                            slot = air.md_u32(v_md).ok_or_else(|| {
                                AirError::Lower(
                                    "invalid acceleration structure air.location_index".to_string(),
                                )
                            })?;
                        }
                    }
                }
                let (_, arg_name) = extract_arg_type_and_name(air, entry, tag_idx + 1);
                ShaderArgKind::AccelerationStructure(AccelStructArgMeta {
                    slot,
                    is_instance,
                    arg_name,
                    fc_predicate_global: fc_pred_gv,
                })
            }
            "air.vertex_input" => {
                let mut location = 0u32;
                for j in (tag_idx + 1)..entry.len() {
                    if let Some("air.location_index") = entry[j].and_then(|id| air.md_str(id)) {
                        if let Some(v_md) = entry.get(j + 1).and_then(|o| *o) {
                            location = air.md_u32(v_md).ok_or_else(|| {
                                AirError::Lower(
                                    "invalid air.vertex_input air.location_index".to_string(),
                                )
                            })?;
                        }
                    }
                }
                let (arg_type_name, arg_name) = extract_arg_type_and_name(air, entry, tag_idx + 1);
                ShaderArgKind::VertexInput(VertexInputMeta {
                    location,
                    arg_type_name,
                    arg_name,
                })
            }
            "air.fragment_input" => {
                let varying = parse_varying_md(air, entry, tag_idx + 1);
                ShaderArgKind::FragmentInput(varying)
            }
            "air.render_target" => {
                let index = entry
                    .get(tag_idx + 1)
                    .and_then(|o| *o)
                    .and_then(|id| air.md_u32(id))
                    .unwrap_or(0);
                let (arg_type_name, arg_name) = extract_arg_type_and_name(air, entry, tag_idx + 1);
                ShaderArgKind::RenderTargetInput {
                    index,
                    arg_type_name,
                    arg_name,
                }
            }
            other if is_tile_or_imageblock_metadata(other) => {
                return Err(Air2Refusal::new(
                    RefusalReason::UnsupportedTileImageblock,
                    &func.name,
                    format!("unsupported tile/imageblock shader argument metadata '{other}'"),
                )
                .into_error());
            }
            other => {
                let builtin = parse_builtin_tag(other).ok_or_else(|| {
                    AirError::Lower(format!("unsupported air shader argument metadata: {other}"))
                })?;
                ShaderArgKind::Builtin(builtin)
            }
        };

        args[aidx_u] = parsed;
    }

    assign_dynamic_resource_slots(&mut args);
    Ok(args)
}

fn is_fc_attr_global_md(air: &AirModule, md_id: usize) -> bool {
    let Some(val_id) = air.md_value_id(md_id) else {
        return false;
    };
    matches!(
        air.module_values.get(val_id),
        Some(AirValue {
            kind: AirValueKind::Global(_),
            ..
        })
    )
}

fn resolve_location_index_md(air: &AirModule, md_id: usize, fallback: u32) -> Result<u32, AirError> {
    if let Some(v) = air.md_u32(md_id) {
        return Ok(v);
    }
    if is_fc_attr_global_md(air, md_id) {
        return Ok(fallback);
    }
    Err(AirError::Lower("invalid air.location_index".to_string()))
}

fn assign_dynamic_resource_slots(args: &mut [ShaderArgKind]) {
    let mut used_tex = 0u32;
    let mut used_samp = 0u32;
    for arg in args.iter() {
        match arg {
            ShaderArgKind::Texture(tm) if tm.slot < 16 => used_tex |= 1u32 << tm.slot,
            ShaderArgKind::Sampler(sm) if sm.slot < 16 => used_samp |= 1u32 << sm.slot,
            _ => {}
        }
    }
    for arg in args.iter_mut() {
        match arg {
            ShaderArgKind::Texture(tm) if tm.slot == u32::MAX => {
                let mut s = 0u32;
                while s < 16 && (used_tex & (1u32 << s)) != 0 {
                    s += 1;
                }
                tm.slot = s.min(15);
                if tm.slot < 16 {
                    used_tex |= 1u32 << tm.slot;
                }
            }
            ShaderArgKind::Sampler(sm) if sm.slot == u32::MAX => {
                let mut s = 0u32;
                while s < 16 && (used_samp & (1u32 << s)) != 0 {
                    s += 1;
                }
                sm.slot = s.min(15);
                if sm.slot < 16 {
                    used_samp |= 1u32 << sm.slot;
                }
            }
            _ => {}
        }
    }
}

fn decode_constexpr_sampler_state(air: &AirModule, gv_val_id: ValueId) -> Option<ConstexprSamplerState> {
    let gidx = match air.module_values.get(gv_val_id) {
        Some(AirValue {
            kind: AirValueKind::Global(gidx),
            ..
        }) => *gidx,
        _ => return None,
    };
    let init_id = air.globals.get(gidx)?.init_val?;
    let init_val = air.module_values.get(init_id)?;
    let w0 = match &init_val.kind {
        AirValueKind::Const(AirConst::Data(words)) => *words.first()?,
        AirValueKind::Const(AirConst::Aggregate(ids)) => {
            let first = air.module_values.get(*ids.first()?)?;
            match first.kind {
                AirValueKind::Const(AirConst::Int(n)) => n,
                AirValueKind::Const(AirConst::Null) => 0,
                _ => return None,
            }
        }
        AirValueKind::Const(AirConst::Int(n)) => *n,
        AirValueKind::Const(AirConst::Null) => 0,
        _ => return None,
    };
    Some(ConstexprSamplerState::decode_air_word(w0))
}

fn parse_constexpr_samplers(air: &AirModule) -> Vec<ConstexprSamplerMeta> {
    let mut out = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    if let Some(nodes) = air.named_metadata.get("air.sampler_states") {
        for &nid in nodes {
            let Some(ops) = air.md_node(nid) else {
                continue;
            };
            if ops.len() < 2 {
                continue;
            }
            if ops[0].and_then(|id| air.md_str(id)) != Some("air.sampler_state") {
                continue;
            }
            let Some(gv_val_id) = ops[1].and_then(|id| air.md_value_id(id)) else {
                continue;
            };
            if !seen.insert(gv_val_id) {
                continue;
            }
            let name = match air.module_values.get(gv_val_id) {
                Some(AirValue {
                    kind: AirValueKind::Global(gidx),
                    ..
                }) => air.globals[*gidx].name.clone(),
                _ => format!("constexpr_sampler_{}", out.len()),
            };
            let state = decode_constexpr_sampler_state(air, gv_val_id);
            out.push(ConstexprSamplerMeta {
                global_val_id: gv_val_id,
                name,
                state,
            });
        }
    }
    // Also recognize `__air_sampler_state*` constant globals even if `!air.sampler_states` was stripped.
    for gv in &air.globals {
        if gv.name.starts_with("__air_sampler_state") && seen.insert(gv.value_id) {
            let state = decode_constexpr_sampler_state(air, gv.value_id);
            out.push(ConstexprSamplerMeta {
                global_val_id: gv.value_id,
                name: gv.name.clone(),
                state,
            });
        }
    }
    out
}

fn extract_arg_type_and_name(
    air: &AirModule,
    entry: &[Option<MdId>],
    start: usize,
) -> (String, String) {
    let mut arg_type_name = String::new();
    let mut arg_name = String::new();
    for j in start..entry.len() {
        let Some(key) = entry[j].and_then(|id| air.md_str(id)) else {
            continue;
        };
        if key == "air.arg_type_name" {
            if let Some(v) = entry.get(j + 1).and_then(|o| *o).and_then(|id| air.md_str(id)) {
                arg_type_name = v.to_string();
            }
        } else if key == "air.arg_name" {
            if let Some(v) = entry.get(j + 1).and_then(|o| *o).and_then(|id| air.md_str(id)) {
                arg_name = v.to_string();
            }
        }
    }
    (arg_type_name, arg_name)
}

fn parse_varying_md(air: &AirModule, entry: &[Option<MdId>], start: usize) -> VaryingMeta {
    let mut user_tag = String::new();
    let mut scan_start = start;
    if let Some(first_str) = entry
        .get(start)
        .and_then(|o| *o)
        .and_then(|id| air.md_str(id))
    {
        if !first_str.starts_with("air.") {
            user_tag = first_str.to_string();
            scan_start = start + 1;
        }
    }

    let mut interpolation = InterpolationMode::Perspective;
    let mut sampling = SamplingMode::Center;
    let mut unused = false;
    let mut explicit_location = parse_user_locn(&user_tag);
    let (arg_type_name, arg_name) = extract_arg_type_and_name(air, entry, scan_start);

    for j in scan_start..entry.len() {
        let Some(key) = entry[j].and_then(|id| air.md_str(id)) else {
            continue;
        };
        match key {
            "air.flat" => interpolation = InterpolationMode::Flat,
            "air.no_perspective" | "air.center_no_perspective" => {
                interpolation = InterpolationMode::Linear;
            }
            "air.perspective" | "air.center_perspective" => {
                interpolation = InterpolationMode::Perspective;
            }
            "air.center" => sampling = SamplingMode::Center,
            "air.centroid" | "air.centroid_perspective" => sampling = SamplingMode::Centroid,
            "air.centroid_no_perspective" => {
                interpolation = InterpolationMode::Linear;
                sampling = SamplingMode::Centroid;
            }
            "air.sample" | "air.sample_perspective" => sampling = SamplingMode::Sample,
            "air.sample_no_perspective" => {
                interpolation = InterpolationMode::Linear;
                sampling = SamplingMode::Sample;
            }
            "air.arg_unused" => unused = true,
            "air.location_index" => {
                if let Some(loc) = entry.get(j + 1).and_then(|o| *o).and_then(|id| air.md_u32(id)) {
                    explicit_location = Some(loc);
                }
            }
            _ => {}
        }
    }

    if user_tag.is_empty() {
        user_tag = arg_name.clone();
    }

    VaryingMeta {
        user_tag,
        arg_name,
        arg_type_name,
        explicit_location,
        interpolation,
        sampling,
        unused,
    }
}

/// Strip an optional `user(...)` wrapper from a Metal varying semantic tag.
pub fn strip_user_tag(tag: &str) -> &str {
    tag.strip_prefix("user(")
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(tag)
}

/// Extract an explicit numeric varying location from Metal `[[user(locnN)]]` / `user(locN)`
/// or OpenGL GLIR semantic tags (`user(front_color)`, `user(back_color)`, `user(sec_front_color)`,
/// `user(sec_back_color)`, `user(fog_coord)`, `user(tex_coordN)`, `user(slotN)`, `user(patchN)`).
pub fn parse_user_locn(tag: &str) -> Option<u32> {
    let inner = strip_user_tag(tag);
    match inner {
        "front_color" => return Some(0),
        "back_color" => return Some(1),
        "sec_front_color" => return Some(2),
        "sec_back_color" => return Some(3),
        "fog_coord" => return Some(4),
        _ => {}
    }
    if let Some(num) = inner.strip_prefix("tex_coord") {
        if !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit()) {
            return num.parse::<u32>().ok().and_then(|n| n.checked_add(5));
        }
        return None;
    }
    let num = inner
        .strip_prefix("locn")
        .or_else(|| inner.strip_prefix("loc"))
        .or_else(|| inner.strip_prefix("slot"))
        .or_else(|| inner.strip_prefix("patch"))?;
    if num.is_empty() || !num.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    num.parse::<u32>().ok()
}

/// Parse Metal texture type strings such as `texture2d<float, sample>`,
/// `texture2d_array<half, sample>`, `texture3d<uint, read>`, `texturecube<float, sample>`,
/// or `depth2d<float, sample>`.
pub fn parse_texture_type_name(
    type_name: &str,
) -> (TextureDim, TextureSampleKind, Option<TextureAccess>) {
    let trimmed = type_name.trim();
    let (base, params) = match trimmed.split_once('<') {
        Some((b, rest)) => (b.trim(), rest.trim_end_matches('>').trim()),
        None => (trimmed, ""),
    };

    let is_depth = base.starts_with("depth");
    let dim = match base {
        "texture1d" | "depth1d" => TextureDim::D1,
        "texture1d_array" | "depth1d_array" => TextureDim::D1Array,
        "texture2d_array" | "depth2d_array" => TextureDim::D2Array,
        "texture2d_ms" | "texture2d_ms_array" | "depth2d_ms" | "depth2d_ms_array" => {
            TextureDim::D2Ms
        }
        "texture3d" => TextureDim::D3,
        "texturecube" | "depthcube" => TextureDim::Cube,
        "texturecube_array" | "depthcube_array" => TextureDim::CubeArray,
        _ => TextureDim::D2,
    };

    let mut parts = params.split(',').map(str::trim);
    let elem_str = parts.next().unwrap_or("");
    let access_str = parts.next().unwrap_or("");

    let sample_kind = if is_depth {
        TextureSampleKind::Depth
    } else {
        match elem_str {
            "half" => TextureSampleKind::Half,
            "int" | "short" | "char" => TextureSampleKind::Sint,
            "uint" | "ushort" | "uchar" => TextureSampleKind::Uint,
            _ => TextureSampleKind::Float,
        }
    };

    let access = match access_str {
        "sample" | "access::sample" => Some(TextureAccess::Sample),
        "read" | "access::read" => Some(TextureAccess::Read),
        "write" | "access::write" => Some(TextureAccess::Write),
        "read_write" | "access::read_write" => Some(TextureAccess::ReadWrite),
        _ => None,
    };

    (dim, sample_kind, access)
}

/// Return true if a Metal type name represents a signed integer scalar or vector.
pub fn is_signed_metal_type_name(type_name: &str) -> bool {
    let s = type_name.trim().strip_prefix("packed_").unwrap_or(type_name.trim());
    matches!(
        s,
        "int"
            | "int2"
            | "int3"
            | "int4"
            | "short"
            | "short2"
            | "short3"
            | "short4"
            | "char"
            | "char2"
            | "char3"
            | "char4"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_texture_type_names_and_user_locations() {
        assert_eq!(
            parse_texture_type_name("texture2d<float, sample>"),
            (TextureDim::D2, TextureSampleKind::Float, Some(TextureAccess::Sample))
        );
        assert_eq!(
            parse_texture_type_name("texture2d_array<half, read>"),
            (TextureDim::D2Array, TextureSampleKind::Half, Some(TextureAccess::Read))
        );
        assert_eq!(
            parse_texture_type_name("texture3d<uint, write>"),
            (TextureDim::D3, TextureSampleKind::Uint, Some(TextureAccess::Write))
        );
        assert_eq!(
            parse_texture_type_name("texturecube<float, sample>"),
            (TextureDim::Cube, TextureSampleKind::Float, Some(TextureAccess::Sample))
        );
        assert_eq!(
            parse_texture_type_name("depth2d<float, sample>"),
            (TextureDim::D2, TextureSampleKind::Depth, Some(TextureAccess::Sample))
        );

        assert_eq!(parse_user_locn("user(locn0)"), Some(0));
        assert_eq!(parse_user_locn("user(locn7)"), Some(7));
        assert_eq!(parse_user_locn("user(front_color)"), Some(0));
        assert_eq!(parse_user_locn("user(back_color)"), Some(1));
        assert_eq!(parse_user_locn("user(sec_front_color)"), Some(2));
        assert_eq!(parse_user_locn("user(sec_back_color)"), Some(3));
        assert_eq!(parse_user_locn("user(fog_coord)"), Some(4));
        assert_eq!(parse_user_locn("user(tex_coord0)"), Some(5));
        assert_eq!(parse_user_locn("user(tex_coord2)"), Some(7));
        assert_eq!(parse_user_locn("user(slot0)"), Some(0));
        assert_eq!(parse_user_locn("user(slot11)"), Some(11));
        assert_eq!(parse_user_locn("user(patch3)"), Some(3));
        assert_eq!(strip_user_tag("user(front_color)"), "front_color");
        assert_eq!(strip_user_tag("custom_var"), "custom_var");
        assert_eq!(parse_user_locn("user(texturecoord)"), None);
        assert_eq!(parse_user_locn("generated(11v_tex_coordDv2_f)"), None);
        assert!(is_signed_metal_type_name("int"));
        assert!(is_signed_metal_type_name("int4"));
        assert!(!is_signed_metal_type_name("uint4"));
        assert!(!is_signed_metal_type_name("float4"));
    }

    #[test]
    fn decodes_constexpr_sampler_air_word() {
        let repeat_norm = ConstexprSamplerState::decode_air_word(0x007b_ff00_0008_0a92);
        assert_eq!(repeat_norm.address, [SamplerAddressMode::Repeat; 3]);
        assert_eq!(repeat_norm.mip_filter, SamplerMipFilter::None);
        assert!(!repeat_norm.pixel_coords);
        assert_eq!(repeat_norm.border_color, SamplerBorderColor::TransparentBlack);

        let edge_pixel = ConstexprSamplerState::decode_air_word(0x007b_ff00_0008_8049);
        assert_eq!(edge_pixel.address, [SamplerAddressMode::ClampToEdge; 3]);
        assert_eq!(edge_pixel.mip_filter, SamplerMipFilter::None);
        assert!(edge_pixel.pixel_coords);
        assert_eq!(edge_pixel.border_color, SamplerBorderColor::TransparentBlack);

        let mip_nearest = ConstexprSamplerState::decode_air_word(0x007b_ff00_0008_2049);
        assert_eq!(mip_nearest.mip_filter, SamplerMipFilter::Nearest);
        let mip_linear = ConstexprSamplerState::decode_air_word(0x007b_ff00_0008_4049);
        assert_eq!(mip_linear.mip_filter, SamplerMipFilter::Linear);

        let mirror_norm = ConstexprSamplerState::decode_air_word(0x007b_ff00_0008_00db);
        assert_eq!(
            mirror_norm.address,
            [SamplerAddressMode::MirroredRepeat; 3]
        );
        assert!(!mirror_norm.pixel_coords);

        let border_black = ConstexprSamplerState::decode_air_word(0x017b_ff00_0008_0000);
        assert_eq!(
            border_black.address,
            [SamplerAddressMode::ClampToBorder; 3]
        );
        assert_eq!(border_black.border_color, SamplerBorderColor::OpaqueBlack);

        let border_white = ConstexprSamplerState::decode_air_word(0x027b_ff00_0008_0000);
        assert_eq!(border_white.border_color, SamplerBorderColor::OpaqueWhite);

        // Mixed S=repeat(2), T=clamp_to_edge(1), R=mirrored_repeat(3).
        let mixed = ConstexprSamplerState::decode_air_word(2 | (1 << 3) | (3 << 6));
        assert_eq!(
            mixed.address,
            [
                SamplerAddressMode::Repeat,
                SamplerAddressMode::ClampToEdge,
                SamplerAddressMode::MirroredRepeat,
            ]
        );
    }
}
