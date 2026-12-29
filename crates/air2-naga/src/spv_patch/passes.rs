// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};

use air2_core::error::AirError;

use super::*;

/// Rewrite non-SubpassData storage images (`OpTypeImage ... Sampled=2`) to
/// `ImageFormat::Unknown` (`0`) and emit the corresponding
/// `StorageImageWriteWithoutFormat` / `StorageImageReadWithoutFormat` capabilities.
///
/// Apple AIR storage textures carry only an element scalar type (`float`, `half`,
/// `uint`, `int`) and no pixel format, so Naga emits a placeholder format such as
/// `Rgba32f`. Vulkan requires either an exact `VkImageView` format match or
/// `ImageFormat::Unknown` with the without-format capability when dispatching
/// against runtime pixel formats like `RGBA16Float` or `RGBA8Unorm`.
pub fn patch_storage_image_unknown_format(words: &[u32]) -> Result<Vec<u32>, AirError> {
    patch_storage_image_unknown_format_for_target(words, true)
}

/// Target-aware storage image format patcher.
///
/// When `allow_read_without_format` is `false` (Intel ANV, Broadcom V3D, Mali PanVK),
/// only write-only (`NonReadable`) storage images are rewritten to `ImageFormat::Unknown`
/// (`StorageImageWriteWithoutFormat`), while readable storage images keep their explicit
/// SPIR-V format so `StorageImageReadWithoutFormat` (capability 55) is never emitted.
pub fn patch_storage_image_unknown_format_for_target(
    words: &[u32],
    allow_read_without_format: bool,
) -> Result<Vec<u32>, AirError> {
    if words.len() < SPV_HDR_WORDS || words[0] != SPV_MAGIC {
        return Err(AirError::Backend("invalid SPIR-V header".to_string()));
    }

    let mut existing_caps: HashSet<u32> = HashSet::new();
    let mut non_writable: HashSet<u32> = HashSet::new();
    let mut non_readable: HashSet<u32> = HashSet::new();
    let mut storage_img_tys: HashSet<u32> = HashSet::new();
    let mut arr_elem_ty: HashMap<u32, u32> = HashMap::new();
    let mut ptr_pointee_ty: HashMap<u32, u32> = HashMap::new();
    let mut storage_vars: Vec<(u32, u32)> = Vec::new(); // (var_id, base_img_ty)
    let mut ptr_img_ty: HashMap<u32, u32> = HashMap::new();
    let mut val_img_ty: HashMap<u32, u32> = HashMap::new();
    let mut img_ty_read: HashSet<u32> = HashSet::new();
    let mut img_ty_write: HashSet<u32> = HashSet::new();

    let mut pos = SPV_HDR_WORDS;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        if wc == 0 || pos + wc > words.len() {
            return Err(AirError::Backend(
                "truncated SPIR-V instruction while scanning storage images".to_string(),
            ));
        }
        let inst = &words[pos..pos + wc];
        pos += wc;

        match op {
            OP_CAPABILITY if wc >= 2 => {
                existing_caps.insert(inst[1]);
            }
            OP_DECORATE if wc >= 3 => {
                if inst[2] == DEC_NON_WRITABLE {
                    non_writable.insert(inst[1]);
                } else if inst[2] == DEC_NON_READABLE {
                    non_readable.insert(inst[1]);
                }
            }
            OP_TYPE_IMAGE if wc >= 9 => {
                let dim = inst[3];
                let sampled = inst[7];
                let fmt = inst[8];
                if sampled == 2 && dim != DIM_SUBPASS_DATA && fmt != 0 {
                    storage_img_tys.insert(inst[1]);
                }
            }
            OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY if wc >= 3 => {
                if storage_img_tys.contains(&inst[2]) {
                    arr_elem_ty.insert(inst[1], inst[2]);
                } else if let Some(&base) = arr_elem_ty.get(&inst[2]) {
                    arr_elem_ty.insert(inst[1], base);
                }
            }
            OP_TYPE_PTR if wc >= 4 => {
                if storage_img_tys.contains(&inst[3]) {
                    ptr_pointee_ty.insert(inst[1], inst[3]);
                } else if let Some(&base) = arr_elem_ty.get(&inst[3]) {
                    ptr_pointee_ty.insert(inst[1], base);
                }
            }
            OP_VARIABLE if wc >= 4 => {
                if let Some(&img_ty) = ptr_pointee_ty.get(&inst[1]) {
                    storage_vars.push((inst[2], img_ty));
                    ptr_img_ty.insert(inst[2], img_ty);
                }
            }
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if wc >= 4 => {
                if let Some(&img_ty) = ptr_img_ty
                    .get(&inst[3])
                    .or_else(|| ptr_pointee_ty.get(&inst[1]))
                {
                    ptr_img_ty.insert(inst[2], img_ty);
                }
            }
            OP_LOAD if wc >= 4 => {
                if storage_img_tys.contains(&inst[1]) {
                    val_img_ty.insert(inst[2], inst[1]);
                } else if let Some(&img_ty) = ptr_img_ty.get(&inst[3]) {
                    val_img_ty.insert(inst[2], img_ty);
                }
            }
            OP_COPY_OBJECT if wc >= 4 => {
                if let Some(&img_ty) = val_img_ty.get(&inst[3]) {
                    val_img_ty.insert(inst[2], img_ty);
                }
                if let Some(&img_ty) = ptr_img_ty.get(&inst[3]) {
                    ptr_img_ty.insert(inst[2], img_ty);
                }
            }
            OP_IMAGE_READ if wc >= 5 => {
                if let Some(&img_ty) = val_img_ty.get(&inst[3]) {
                    img_ty_read.insert(img_ty);
                }
            }
            OP_IMAGE_WRITE if wc >= 4 => {
                if let Some(&img_ty) = val_img_ty.get(&inst[1]) {
                    img_ty_write.insert(img_ty);
                }
            }
            _ => {}
        }
    }

    if storage_img_tys.is_empty() {
        return Ok(words.to_vec());
    }

    for &(vid, img_ty) in &storage_vars {
        if !non_readable.contains(&vid) {
            img_ty_read.insert(img_ty);
        }
        if !non_writable.contains(&vid) {
            img_ty_write.insert(img_ty);
        }
    }

    let rewrite_tys: HashSet<u32> = if allow_read_without_format {
        storage_img_tys
    } else {
        storage_img_tys
            .into_iter()
            .filter(|ty| !img_ty_read.contains(ty))
            .collect()
    };

    if rewrite_tys.is_empty() {
        return Ok(words.to_vec());
    }

    let need_read = rewrite_tys.iter().any(|ty| img_ty_read.contains(ty));
    let mut need_write = rewrite_tys.iter().any(|ty| img_ty_write.contains(ty));
    if !need_read && !need_write {
        need_write = true;
    }

    let mut caps_to_add = Vec::new();
    if need_read && !existing_caps.contains(&CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT) {
        caps_to_add.push(CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT);
    }
    if need_write && !existing_caps.contains(&CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT) {
        caps_to_add.push(CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
    }

    let mut out = Vec::with_capacity(words.len() + caps_to_add.len() * 2);
    out.extend_from_slice(&words[..SPV_HDR_WORDS]);
    let mut emitted_caps = caps_to_add.is_empty();

    pos = SPV_HDR_WORDS;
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

        if op == OP_TYPE_IMAGE && wc >= 9 && rewrite_tys.contains(&inst[1]) {
            out.extend_from_slice(&inst[..8]);
            out.push(0); // ImageFormat = Unknown
            out.extend_from_slice(&inst[9..]);
        } else {
            out.extend_from_slice(inst);
        }
    }

    if !emitted_caps {
        for &cap in &caps_to_add {
            out.push(pack_hdr(2, OP_CAPABILITY));
            out.push(cap);
        }
    }

    Ok(out)
}

/// Rewrite any residual `OpLogicalNotEqual` instructions into `OpLogicalNot`,
/// `OpCopyObject`, or `OpLogicalNot` + `OpSelect` to avoid driver miscompilation
/// of `OpLogicalNotEqual` on Mali Vulkan drivers.
pub fn patch_logical_not_equal(words: &[u32]) -> Result<Vec<u32>, AirError> {
    if words.len() < SPV_HDR_WORDS || words[0] != SPV_MAGIC {
        return Err(AirError::Backend("invalid SPIR-V header".to_string()));
    }
    let mut const_bools: HashMap<u32, bool> = HashMap::new();
    let mut has_lne = false;

    let mut pos = SPV_HDR_WORDS;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        if wc == 0 || pos + wc > words.len() {
            return Err(AirError::Backend("corrupt SPIR-V instruction stream".to_string()));
        }
        let inst = &words[pos..pos + wc];
        match op {
            OP_CONSTANT_TRUE if wc == 3 => {
                const_bools.insert(inst[2], true);
            }
            OP_CONSTANT_FALSE if wc == 3 => {
                const_bools.insert(inst[2], false);
            }
            OP_LOGICAL_NOT_EQUAL if wc == 5 => {
                has_lne = true;
            }
            _ => {}
        }
        pos += wc;
    }

    if !has_lne {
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

    let mut out = Vec::with_capacity(words.len() + 16);
    out.extend_from_slice(&words[..SPV_HDR_WORDS]);

    let mut pos = SPV_HDR_WORDS;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        let inst = &words[pos..pos + wc];
        pos += wc;

        if op == OP_LOGICAL_NOT_EQUAL && wc == 5 {
            let ty = inst[1];
            let res = inst[2];
            let a = inst[3];
            let b = inst[4];
            match (const_bools.get(&a).copied(), const_bools.get(&b).copied()) {
                (Some(true), _) => {
                    out.extend_from_slice(&[pack_hdr(4, OP_LOGICAL_NOT), ty, res, b]);
                }
                (_, Some(true)) => {
                    out.extend_from_slice(&[pack_hdr(4, OP_LOGICAL_NOT), ty, res, a]);
                }
                (Some(false), _) => {
                    out.extend_from_slice(&[pack_hdr(4, OP_COPY_OBJECT), ty, res, b]);
                }
                (_, Some(false)) => {
                    out.extend_from_slice(&[pack_hdr(4, OP_COPY_OBJECT), ty, res, a]);
                }
                _ => {
                    let not_a = alloc_id()?;
                    out.extend_from_slice(&[pack_hdr(4, OP_LOGICAL_NOT), ty, not_a, a]);
                    out.extend_from_slice(&[pack_hdr(6, OP_SELECT), ty, res, b, not_a, a]);
                }
            }
        } else {
            out.extend_from_slice(inst);
        }
    }
    out[3] = next_id;
    Ok(out)
}

/// Strip `StorageBuffer16BitAccess` / `UniformAndStorageBuffer16BitAccess` capabilities
/// (and redundant `SPV_KHR_16bit_storage` extension) when Naga emits them unconditionally
/// for `OpTypeFloat 16` arithmetic without any actual 16-bit `StorageBuffer` or `Uniform`
/// interface variables.
pub fn strip_unused_16bit_storage_caps(words: &[u32]) -> Result<Vec<u32>, AirError> {
    if words.len() < SPV_HDR_WORDS || words[0] != SPV_MAGIC {
        return Err(AirError::Backend("invalid SPIR-V header".to_string()));
    }

    let mut has_16bit_cap = false;
    let mut has_4433 = false;
    let mut has_other_16bit_storage_cap = false;
    let mut types_16bit: HashSet<u32> = HashSet::new();
    let mut ptr_info: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut vars: Vec<(u32, u32)> = Vec::new();
    let mut composite_children: Vec<(u32, Vec<u32>)> = Vec::new();

    let mut pos = SPV_HDR_WORDS;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        if wc == 0 || pos + wc > words.len() {
            return Err(AirError::Backend(
                "truncated SPIR-V instruction while scanning 16-bit storage caps".to_string(),
            ));
        }
        let inst = &words[pos..pos + wc];
        pos += wc;

        match op {
            OP_CAPABILITY if wc >= 2 => match inst[1] {
                CAP_STORAGE_BUF_16BIT => {
                    has_16bit_cap = true;
                    has_4433 = true;
                }
                CAP_UNIFORM_STORAGE_BUF_16BIT => {
                    has_16bit_cap = true;
                }
                CAP_STORAGE_PUSH_CONST_16BIT | CAP_STORAGE_IO_16BIT => {
                    has_other_16bit_storage_cap = true;
                }
                _ => {}
            },
            OP_TYPE_FLOAT | OP_TYPE_INT if wc >= 3 => {
                if inst[2] == 16 {
                    types_16bit.insert(inst[1]);
                }
            }
            OP_TYPE_VEC | OP_TYPE_MATRIX | OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY if wc >= 3 => {
                composite_children.push((inst[1], vec![inst[2]]));
            }
            OP_TYPE_STRUCT if wc >= 2 => {
                composite_children.push((inst[1], inst[2..].to_vec()));
            }
            OP_TYPE_PTR if wc >= 4 => {
                ptr_info.insert(inst[1], (inst[2], inst[3]));
            }
            OP_VARIABLE if wc >= 4 => {
                vars.push((inst[1], inst[3]));
            }
            _ => {}
        }
    }

    if !has_16bit_cap {
        return Ok(words.to_vec());
    }

    // Fixed-point propagate 16-bit element containment through composite types.
    loop {
        let mut changed = false;
        for (ty_id, children) in &composite_children {
            if !types_16bit.contains(ty_id) && children.iter().any(|c| types_16bit.contains(c)) {
                types_16bit.insert(*ty_id);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut need_ssbo_16bit = false;
    let mut need_ubo_16bit = false;
    for (ptr_ty, sc) in vars {
        if let Some(&(ptr_sc, pointee)) = ptr_info.get(&ptr_ty) {
            let eff_sc = if ptr_sc == sc { sc } else { ptr_sc };
            if types_16bit.contains(&pointee) {
                if eff_sc == SC_STORAGE_BUF {
                    need_ssbo_16bit = true;
                } else if eff_sc == SC_UNIFORM {
                    need_ubo_16bit = true;
                }
            }
        }
    }
    let keep_4434 = need_ubo_16bit || (need_ssbo_16bit && !has_4433);
    let keep_ext = need_ssbo_16bit || need_ubo_16bit || has_other_16bit_storage_cap;

    let mut out = Vec::with_capacity(words.len());
    out.extend_from_slice(&words[..SPV_HDR_WORDS]);
    pos = SPV_HDR_WORDS;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        let inst = &words[pos..pos + wc];
        pos += wc;

        if op == OP_CAPABILITY && wc >= 2 {
            if inst[1] == CAP_STORAGE_BUF_16BIT && !need_ssbo_16bit {
                continue;
            }
            if inst[1] == CAP_UNIFORM_STORAGE_BUF_16BIT && !keep_4434 {
                continue;
            }
        } else if op == OP_EXTENSION
            && wc >= 2
            && !keep_ext
            && decode_spv_string(&inst[1..]) == "SPV_KHR_16bit_storage"
        {
            continue;
        }
        out.extend_from_slice(inst);
    }

    Ok(out)
}

