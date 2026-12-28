// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};

use air2_core::error::AirError;

use super::*;

/// Graphics SPIR-V post-patching metadata describing compositor features lowered
/// via sentinel bindings/locations in `air2-naga`.
#[derive(Debug, Clone, Copy, Default)]
pub struct GraphicsPatchInfo {
    pub fragment_bind_group: u32,
    pub color_input_mask: u32,
    pub uses_layer: bool,
    pub writes_stencil: bool,
}


/// Collected SPIR-V symbols needed to rewrite graphics compositor features.
struct GraphicsSpvTargets {
    existing_caps: HashSet<u32>,
    has_stencil_ext: bool,
    entry_point_id: Option<u32>,
    var_info: HashMap<u32, (u32, u32)>,
    layer_vars: HashSet<u32>,
    stencil_vars: HashSet<u32>,
    /// Map from global variable ID -> (input_attachment_index, original OpTypeImage ID).
    input_att_vars: HashMap<u32, (u32, u32)>,
    orig_img_tys_needed: Vec<u32>,
    i32_ty: Option<u32>,
    ivec2_ty: Option<u32>,
    ivec2_zero: Option<u32>,
}

fn scan_graphics_spirv_targets(
    words: &[u32],
    info: &GraphicsPatchInfo,
) -> Result<GraphicsSpvTargets, AirError> {
    let mut existing_caps: HashSet<u32> = HashSet::new();
    let mut has_stencil_ext = false;
    let mut entry_point_id: Option<u32> = None;
    let mut image_sampled_ty: HashMap<u32, u32> = HashMap::new();
    let mut ptr_info: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut var_info: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut var_set: HashMap<u32, u32> = HashMap::new();
    let mut var_binding: HashMap<u32, u32> = HashMap::new();
    let mut layer_vars: HashSet<u32> = HashSet::new();
    let mut stencil_vars: HashSet<u32> = HashSet::new();
    let mut i32_ty: Option<u32> = None;
    let mut ivec2_ty: Option<u32> = None;
    let mut i32_zero_ids: HashSet<u32> = HashSet::new();
    let mut ivec2_zero: Option<u32> = None;

    let mut pos = SPV_HDR_WORDS;
    let mut in_funcs = false;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        if wc == 0 || pos + wc > words.len() {
            return Err(AirError::Backend("corrupt SPIR-V instruction stream".to_string()));
        }
        let inst = &words[pos..pos + wc];
        match op {
            OP_CAPABILITY if wc == 2 => {
                existing_caps.insert(inst[1]);
            }
            OP_EXTENSION if wc >= 2 => {
                if decode_spv_string(&inst[1..]) == "SPV_EXT_shader_stencil_export" {
                    has_stencil_ext = true;
                }
            }
            OP_ENTRY_POINT if wc >= 4 => {
                if entry_point_id.is_none() {
                    entry_point_id = Some(inst[2]);
                }
            }
            OP_DECORATE if wc == 4 => match inst[2] {
                DEC_DESCRIPTOR_SET => {
                    var_set.insert(inst[1], inst[3]);
                }
                DEC_BINDING => {
                    var_binding.insert(inst[1], inst[3]);
                }
                DEC_LOCATION => {
                    if inst[3] == crate::graphics::SENTINEL_LOC_LAYER {
                        layer_vars.insert(inst[1]);
                    } else if inst[3] == crate::graphics::SENTINEL_LOC_STENCIL {
                        stencil_vars.insert(inst[1]);
                    }
                }
                _ => {}
            },
            OP_TYPE_INT if wc == 4 && inst[2] == 32 && inst[3] == 1 => {
                i32_ty.get_or_insert(inst[1]);
            }
            OP_TYPE_VEC if wc == 4 && inst[3] == 2 && i32_ty == Some(inst[2]) => {
                ivec2_ty.get_or_insert(inst[1]);
            }
            OP_CONSTANT if wc == 4 && i32_ty == Some(inst[1]) && inst[3] == 0 => {
                i32_zero_ids.insert(inst[2]);
            }
            OP_CONSTANT_COMPOSITE
                if wc == 5
                    && ivec2_ty == Some(inst[1])
                    && i32_zero_ids.contains(&inst[3])
                    && i32_zero_ids.contains(&inst[4]) =>
            {
                ivec2_zero.get_or_insert(inst[2]);
            }
            OP_CONSTANT_NULL if wc == 3 && ivec2_ty == Some(inst[1]) => {
                ivec2_zero.get_or_insert(inst[2]);
            }
            OP_TYPE_IMAGE if wc >= 9 => {
                image_sampled_ty.insert(inst[1], inst[2]);
            }
            OP_TYPE_PTR if wc == 4 => {
                ptr_info.insert(inst[1], (inst[2], inst[3]));
            }
            OP_FUNCTION => {
                in_funcs = true;
            }
            OP_VARIABLE if !in_funcs && wc >= 4 => {
                var_info.insert(inst[2], (inst[1], inst[3]));
            }
            _ => {}
        }
        pos += wc;
    }

    // Identify fragment color input attachment variables (binding BASE..BASE+8 on fragment_bind_group).
    let mut input_att_vars: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut orig_img_tys_needed: Vec<u32> = Vec::new();
    let mut orig_img_tys_seen: HashSet<u32> = HashSet::new();
    if info.color_input_mask != 0 {
        let mut var_ids: Vec<u32> = var_info.keys().copied().collect();
        var_ids.sort_unstable();
        let att_range =
            crate::graphics::INPUT_ATT_BINDING_BASE..(crate::graphics::INPUT_ATT_BINDING_BASE + 8);
        for vid in var_ids {
            let (pty, sc) = var_info[&vid];
            if sc != SC_UNIFORM_CONST {
                continue;
            }
            if var_set.get(&vid).copied().unwrap_or(0) != info.fragment_bind_group {
                continue;
            }
            let Some(&b) = var_binding.get(&vid) else {
                continue;
            };
            if !att_range.contains(&b) {
                continue;
            }
            let att_idx = b - crate::graphics::INPUT_ATT_BINDING_BASE;
            if (info.color_input_mask & (1u32 << att_idx)) == 0 {
                continue;
            }
            let Some(&(psc, img_ty)) = ptr_info.get(&pty) else {
                continue;
            };
            if psc != SC_UNIFORM_CONST || !image_sampled_ty.contains_key(&img_ty) {
                continue;
            }
            input_att_vars.insert(vid, (att_idx, img_ty));
            if orig_img_tys_seen.insert(img_ty) {
                orig_img_tys_needed.push(img_ty);
            }
        }
    }

    Ok(GraphicsSpvTargets {
        existing_caps,
        has_stencil_ext,
        entry_point_id,
        var_info,
        layer_vars,
        stencil_vars,
        input_att_vars,
        orig_img_tys_needed,
        i32_ty,
        ivec2_ty,
        ivec2_zero,
    })
}

/// Patch Vulkan 1.3 graphics SPIR-V emitted by Naga for features without native
/// Naga 31 IR nodes:
/// - Fragment `[[color(n)]]` framebuffer fetch (`OpTypeImage SubpassData` +
///   `InputAttachmentIndex n` + `OpImageRead` + `Capability InputAttachment`).
/// - Layered rendering `[[render_target_array_index]]` (`BuiltIn Layer` +
///   `Capability ShaderLayer`).
/// - Fragment `[[stencil]]` export (`BuiltIn FragStencilRefEXT` +
///   `SPV_EXT_shader_stencil_export` + `Capability StencilExportEXT` +
///   `StencilRefReplacingEXT`).
pub fn patch_graphics_spirv(words: &[u32], info: &GraphicsPatchInfo) -> Result<Vec<u32>, AirError> {
    if info.color_input_mask == 0 && !info.uses_layer && !info.writes_stencil {
        return Ok(words.to_vec());
    }
    if words.len() < SPV_HDR_WORDS || words[0] != SPV_MAGIC {
        return Err(AirError::Backend("invalid SPIR-V header".to_string()));
    }

    let targets = scan_graphics_spirv_targets(words, info)?;
    if targets.input_att_vars.is_empty()
        && targets.layer_vars.is_empty()
        && targets.stencil_vars.is_empty()
    {
        return Ok(words.to_vec());
    }

    let mut next_id = words[3];
    let mut alloc_id = || -> Result<u32, AirError> {
        let id = next_id;
        next_id = next_id
            .checked_add(1)
            .ok_or_else(|| AirError::Backend("SPIR-V ID space exhausted".to_string()))?;
        Ok(id)
    };

    // Allocate dedicated SubpassData OpTypeImage + OpTypePointer per distinct element image type.
    let mut subpass_types: HashMap<u32, (u32, u32)> = HashMap::new();
    for &orig_img_ty in &targets.orig_img_tys_needed {
        let sub_img = alloc_id()?;
        let sub_ptr = alloc_id()?;
        subpass_types.insert(orig_img_ty, (sub_img, sub_ptr));
    }

    // Ensure a constant `(0, 0)` `ivec2` exists for Vulkan `SubpassData` `OpImageRead`
    // relative coordinates, even when the module was lowered with WGSL-style `frag_pos.xy` coords.
    let mut synth_i32_ty: Option<u32> = None;
    let mut synth_ivec2_ty: Option<(u32, u32)> = None;
    let mut synth_ivec2_zero: Option<(u32, u32)> = None;
    let subpass_zero_coord = if !targets.input_att_vars.is_empty() {
        if let Some(id) = targets.ivec2_zero {
            Some(id)
        } else {
            let i32_id = match targets.i32_ty {
                Some(id) => id,
                None => {
                    let id = alloc_id()?;
                    synth_i32_ty = Some(id);
                    id
                }
            };
            let ivec2_id = match targets.ivec2_ty {
                Some(id) => id,
                None => {
                    let id = alloc_id()?;
                    synth_ivec2_ty = Some((id, i32_id));
                    id
                }
            };
            let zero_id = alloc_id()?;
            synth_ivec2_zero = Some((zero_id, ivec2_id));
            Some(zero_id)
        }
    } else {
        None
    };

    let mut caps_to_add: Vec<u32> = Vec::new();
    if !targets.input_att_vars.is_empty() && !targets.existing_caps.contains(&CAP_INPUT_ATT) {
        caps_to_add.push(CAP_INPUT_ATT);
    }
    if !targets.layer_vars.is_empty() && !targets.existing_caps.contains(&CAP_SHADER_LAYER) {
        caps_to_add.push(CAP_SHADER_LAYER);
    }
    if !targets.stencil_vars.is_empty() && !targets.existing_caps.contains(&CAP_STENCIL_EXPORT_EXT)
    {
        caps_to_add.push(CAP_STENCIL_EXPORT_EXT);
    }
    let add_stencil_ext = !targets.stencil_vars.is_empty() && !targets.has_stencil_ext;
    let add_stencil_mode = !targets.stencil_vars.is_empty();

    let mut sorted_input_atts: Vec<(u32, u32)> = targets
        .input_att_vars
        .iter()
        .map(|(&vid, &(att_idx, _))| (vid, att_idx))
        .collect();
    sorted_input_atts.sort_unstable();

    let mut out = Vec::with_capacity(words.len() + 64);
    out.push(words[0]);
    out.push(words[1]);
    out.push(words[2]);
    out.push(next_id);
    out.push(words[4]);

    let mut emitted_caps = caps_to_add.is_empty();
    let mut emitted_exts = !add_stencil_ext;
    let mut seen_entry_point = false;
    let mut emitted_exec_modes = !add_stencil_mode;
    let mut emitted_input_decs = sorted_input_atts.is_empty();
    let mut emitted_zero_coord = synth_ivec2_zero.is_none();
    let mut subpass_loaded_ids: HashSet<u32> = HashSet::new();

    let mut in_funcs = false;
    let mut pos = SPV_HDR_WORDS;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        let inst = &words[pos..pos + wc];
        pos += wc;

        if !emitted_caps && op != OP_CAPABILITY {
            for &cap in &caps_to_add {
                out.push(pack_hdr(2, OP_CAPABILITY));
                out.push(cap);
            }
            emitted_caps = true;
        }
        if !emitted_exts && op != OP_CAPABILITY && op != OP_EXTENSION {
            let ext_words = encode_spv_string("SPV_EXT_shader_stencil_export");
            out.push(pack_hdr(1 + ext_words.len(), OP_EXTENSION));
            out.extend_from_slice(&ext_words);
            emitted_exts = true;
        }
        if !emitted_exec_modes
            && seen_entry_point
            && op != OP_ENTRY_POINT
            && op != OP_EXEC_MODE
            && op != OP_EXEC_MODE_ID
        {
            if let Some(ep) = targets.entry_point_id {
                out.push(pack_hdr(3, OP_EXEC_MODE));
                out.push(ep);
                out.push(EXEC_STENCIL_REF_REPLACING_EXT);
            }
            emitted_exec_modes = true;
        }
        if !emitted_input_decs && !is_pre_types_section(op) {
            for &(vid, att_idx) in &sorted_input_atts {
                out.push(pack_hdr(4, OP_DECORATE));
                out.push(vid);
                out.push(DEC_INPUT_ATT_INDEX);
                out.push(att_idx);
            }
            emitted_input_decs = true;
        }

        if op == OP_ENTRY_POINT {
            seen_entry_point = true;
        } else if op == OP_FUNCTION {
            if !emitted_zero_coord {
                if let Some(i32_id) = synth_i32_ty {
                    out.push(pack_hdr(4, OP_TYPE_INT));
                    out.push(i32_id);
                    out.push(32);
                    out.push(1);
                }
                if let Some((ivec2_id, i32_id)) = synth_ivec2_ty {
                    out.push(pack_hdr(4, OP_TYPE_VEC));
                    out.push(ivec2_id);
                    out.push(i32_id);
                    out.push(2);
                }
                if let Some((zero_id, ivec2_id)) = synth_ivec2_zero {
                    out.push(pack_hdr(3, OP_CONSTANT_NULL));
                    out.push(ivec2_id);
                    out.push(zero_id);
                }
                emitted_zero_coord = true;
            }
            in_funcs = true;
        }

        match op {
            OP_DECORATE if wc >= 3 && targets.layer_vars.contains(&inst[1]) => {
                if wc == 4
                    && inst[2] == DEC_LOCATION
                    && inst[3] == crate::graphics::SENTINEL_LOC_LAYER
                {
                    out.push(pack_hdr(4, OP_DECORATE));
                    out.push(inst[1]);
                    out.push(DEC_BUILTIN);
                    out.push(BI_LAYER);
                } else if inst[2] == DEC_FLAT
                    && targets.var_info.get(&inst[1]).map(|&(_, sc)| sc) != Some(SC_INPUT)
                {
                    // Strip Flat decoration from vertex Output BuiltIn Layer; keep Flat on fragment Input.
                } else {
                    out.extend_from_slice(inst);
                }
            }
            OP_DECORATE
                if wc == 4
                    && targets.stencil_vars.contains(&inst[1])
                    && inst[2] == DEC_LOCATION
                    && inst[3] == crate::graphics::SENTINEL_LOC_STENCIL =>
            {
                out.push(pack_hdr(4, OP_DECORATE));
                out.push(inst[1]);
                out.push(DEC_BUILTIN);
                out.push(BI_FRAG_STENCIL_REF_EXT);
            }
            OP_TYPE_IMAGE if wc >= 9 => {
                out.extend_from_slice(inst);
                if let Some(&(sub_img, sub_ptr)) = subpass_types.get(&inst[1]) {
                    let sampled_ty = inst[2];
                    // OpTypeImage %sub_img %sampled_ty SubpassData 0 0 0 2 Unknown
                    out.push(pack_hdr(9, OP_TYPE_IMAGE));
                    out.push(sub_img);
                    out.push(sampled_ty);
                    out.push(DIM_SUBPASS_DATA);
                    out.push(0); // Depth = 0
                    out.push(0); // Arrayed = 0
                    out.push(0); // MS = 0
                    out.push(2); // Sampled = 2 (storage/input attachment)
                    out.push(0); // ImageFormat = Unknown
                    // OpTypePointer %sub_ptr UniformConstant %sub_img
                    out.push(pack_hdr(4, OP_TYPE_PTR));
                    out.push(sub_ptr);
                    out.push(SC_UNIFORM_CONST);
                    out.push(sub_img);
                }
            }
            OP_VARIABLE if !in_funcs && wc >= 4 => {
                if let Some(&(_, orig_img_ty)) = targets.input_att_vars.get(&inst[2]) {
                    let (_, sub_ptr) = subpass_types[&orig_img_ty];
                    out.push(inst[0]);
                    out.push(sub_ptr);
                    out.extend_from_slice(&inst[2..]);
                } else {
                    out.extend_from_slice(inst);
                }
            }
            OP_LOAD if in_funcs && wc >= 4 => {
                if let Some(&(_, orig_img_ty)) = targets.input_att_vars.get(&inst[3]) {
                    let (sub_img, _) = subpass_types[&orig_img_ty];
                    subpass_loaded_ids.insert(inst[2]);
                    out.push(inst[0]);
                    out.push(sub_img);
                    out.extend_from_slice(&inst[2..]);
                } else {
                    out.extend_from_slice(inst);
                }
            }
            OP_IMAGE_FETCH if in_funcs && wc >= 5 && subpass_loaded_ids.contains(&inst[3]) => {
                // Rewrite OpImageFetch %res_ty %res %img %coord [Lod %0] ->
                // OpImageRead %res_ty %res %img %ivec2_zero (Vulkan SubpassData uses relative (0, 0)).
                out.push(pack_hdr(5, OP_IMAGE_READ));
                out.push(inst[1]);
                out.push(inst[2]);
                out.push(inst[3]);
                out.push(subpass_zero_coord.unwrap_or(inst[4]));
            }
            _ => out.extend_from_slice(inst),
        }
    }

    if !emitted_input_decs {
        for &(vid, att_idx) in &sorted_input_atts {
            out.push(pack_hdr(4, OP_DECORATE));
            out.push(vid);
            out.push(DEC_INPUT_ATT_INDEX);
            out.push(att_idx);
        }
    }

    Ok(out)
}
