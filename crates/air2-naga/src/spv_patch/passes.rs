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
    if words.len() < SPV_HDR_WORDS || words[0] != SPV_MAGIC {
        return Err(AirError::Backend("invalid SPIR-V header".to_string()));
    }

    let mut existing_caps: HashSet<u32> = HashSet::new();
    let mut non_writable: HashSet<u32> = HashSet::new();
    let mut non_readable: HashSet<u32> = HashSet::new();
    let mut storage_img_tys: HashSet<u32> = HashSet::new();
    let mut storage_arr_tys: HashSet<u32> = HashSet::new();
    let mut storage_ptr_tys: HashSet<u32> = HashSet::new();
    let mut storage_vars: HashSet<u32> = HashSet::new();
    let mut storage_ptrs: HashSet<u32> = HashSet::new();
    let mut storage_vals: HashSet<u32> = HashSet::new();
    let mut has_image_read = false;
    let mut has_image_write = false;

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
                if storage_img_tys.contains(&inst[2]) || storage_arr_tys.contains(&inst[2]) {
                    storage_arr_tys.insert(inst[1]);
                }
            }
            OP_TYPE_PTR if wc >= 4 => {
                if storage_img_tys.contains(&inst[3]) || storage_arr_tys.contains(&inst[3]) {
                    storage_ptr_tys.insert(inst[1]);
                }
            }
            OP_VARIABLE if wc >= 4 => {
                if storage_ptr_tys.contains(&inst[1]) {
                    storage_vars.insert(inst[2]);
                    storage_ptrs.insert(inst[2]);
                }
            }
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if wc >= 4 => {
                if storage_ptrs.contains(&inst[3]) || storage_ptr_tys.contains(&inst[1]) {
                    storage_ptrs.insert(inst[2]);
                }
            }
            OP_LOAD if wc >= 4 => {
                if storage_img_tys.contains(&inst[1]) || storage_ptrs.contains(&inst[3]) {
                    storage_vals.insert(inst[2]);
                }
            }
            OP_COPY_OBJECT if wc >= 4 => {
                if storage_vals.contains(&inst[3]) {
                    storage_vals.insert(inst[2]);
                }
                if storage_ptrs.contains(&inst[3]) {
                    storage_ptrs.insert(inst[2]);
                }
            }
            OP_IMAGE_READ if wc >= 5 => {
                if storage_vals.contains(&inst[3]) {
                    has_image_read = true;
                }
            }
            OP_IMAGE_WRITE if wc >= 4 => {
                if storage_vals.contains(&inst[1]) {
                    has_image_write = true;
                }
            }
            _ => {}
        }
    }

    if storage_img_tys.is_empty() {
        return Ok(words.to_vec());
    }

    let mut need_read = has_image_read;
    let mut need_write = has_image_write;
    for &vid in &storage_vars {
        if !non_readable.contains(&vid) {
            need_read = true;
        }
        if !non_writable.contains(&vid) {
            need_write = true;
        }
    }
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

        if op == OP_TYPE_IMAGE && wc >= 9 && storage_img_tys.contains(&inst[1]) {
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

