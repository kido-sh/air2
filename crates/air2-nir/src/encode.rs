// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Encoder serializing canonical [`air2_lower::LirProgram`] into versioned binary `AIRN` v1.

use std::collections::HashMap;
use std::sync::Arc;

use air2_core::caps::TargetCaps;
use air2_core::error::AirError;
use air2_core::graphics_ir::ShaderStageKind;
use air2_lower::{
    lir_type_layout, AirLowerOptions, LirMatrixElem, LirParamKind, LirProgram, LirType, LirValId,
    PointerModel, PtrSpace, RootId, StorageElemKind,
};

use crate::encode_func::encode_func;
use crate::encode_tables::{
    add_const, encode_space, pad_to_4, write_padded_str, write_u32, write_u64,
};
use crate::format::{
    crc32_ieee, AIRN_CONST_DATA_BYTES, AIRN_FLAG_HAS_DYN_TG, AIRN_FLAG_HAS_FLOAT16,
    AIRN_FLAG_HAS_INT64, AIRN_FLAG_HAS_STORAGE_16BIT, AIRN_FLAG_HAS_STORAGE_8BIT,
    AIRN_FLAG_HAS_SUBGROUPS, AIRN_MAGIC, AIRN_NO_SSA, AIRN_ROOT_BLOCK_VERSION,
    AIRN_SPV_COMPAT_VERSION, AIRN_STAGE_COMPUTE, AIRN_STAGE_FRAGMENT, AIRN_STAGE_VERTEX,
    AIRN_TY_ARRAY, AIRN_TY_BOOL, AIRN_TY_FLOAT, AIRN_TY_MATRIX8X8, AIRN_TY_OPAQUE, AIRN_TY_PTR,
    AIRN_TY_SINT, AIRN_TY_STRUCT, AIRN_TY_UINT, AIRN_TY_VEC, AIRN_TY_VOID, AIRN_VERSION,
};

pub(crate) struct TypeDesc {
    kind: u8,
    bit_size: u8,
    vec_len: u8,
    sub_kind: u8,
    elem_type: u32,
    count: u32,
    byte_size: u32,
}

pub(crate) struct ConstEntry {
    pub(crate) type_id: u32,
    pub(crate) kind: u32,
    pub(crate) val_lo: u64,
    pub(crate) val_hi_or_len: u64,
    pub(crate) data: Vec<u8>,
}

pub(crate) struct EncInst {
    pub(crate) opcode: u16,
    pub(crate) subop: u16,
    pub(crate) result_ssa: u32,
    pub(crate) type_id: u32,
    pub(crate) extra: Vec<u32>,
}

pub(crate) struct EncFunc {
    pub(crate) name: String,
    pub(crate) is_entry: bool,
    pub(crate) ret_type: u32,
    pub(crate) params: Vec<[u32; 5]>,
    pub(crate) num_ssa_defs: u32,
    pub(crate) locals: Vec<[u32; 4]>,
    pub(crate) phis: Vec<[u32; 2]>,
    pub(crate) insts: Vec<EncInst>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum FastTypePtr {
    Vec(usize, u8),
    Array(usize, u32),
    Struct(usize, usize, bool),
}

fn fast_type_ptr(ty: &LirType) -> Option<FastTypePtr> {
    match ty {
        LirType::Vec { elem, len } => Some(FastTypePtr::Vec(Arc::as_ptr(elem) as usize, *len)),
        LirType::Array { elem, len } => Some(FastTypePtr::Array(Arc::as_ptr(elem) as usize, *len)),
        LirType::Struct { fields, packed } => Some(FastTypePtr::Struct(
            fields.as_ptr() as usize,
            fields.len(),
            *packed,
        )),
        _ => None,
    }
}

pub(crate) struct TypePool {
    descs: Vec<TypeDesc>,
    struct_fields: Vec<u32>,
    cache: HashMap<LirType, u32>,
    // Pointer-identity fast cache for Arc-shared composites; every key's Arc is strongly retained
    // inside `cache` for the lifetime of TypePool so addresses cannot be recycled.
    ptr_cache: HashMap<FastTypePtr, u32>,
}

impl TypePool {
    fn new() -> Self {
        Self {
            descs: Vec::new(),
            struct_fields: Vec::new(),
            cache: HashMap::new(),
            ptr_cache: HashMap::new(),
        }
    }

    pub(crate) fn intern(&mut self, ty: &LirType) -> u32 {
        let fast_key = fast_type_ptr(ty);
        if let Some(fk) = fast_key {
            if let Some(&id) = self.ptr_cache.get(&fk) {
                return id;
            }
        }
        let key = match ty {
            LirType::Ptr { .. } => &LirType::Ptr {
                space: PtrSpace::Device,
            },
            other => other,
        };
        if let Some(&id) = self.cache.get(key) {
            return id;
        }
        let (byte_size, _) = lir_type_layout(ty);
        let desc = match ty {
            LirType::Void => TypeDesc {
                kind: AIRN_TY_VOID,
                bit_size: 0,
                vec_len: 0,
                sub_kind: 0,
                elem_type: 0,
                count: 0,
                byte_size: 0,
            },
            LirType::Bool => TypeDesc {
                kind: AIRN_TY_BOOL,
                bit_size: 1,
                vec_len: 1,
                sub_kind: 0,
                elem_type: 0,
                count: 0,
                byte_size: 1,
            },
            LirType::Int { bits, signed } => TypeDesc {
                kind: if *signed { AIRN_TY_SINT } else { AIRN_TY_UINT },
                bit_size: *bits,
                vec_len: 1,
                sub_kind: 0,
                elem_type: 0,
                count: 0,
                byte_size,
            },
            LirType::F16 => TypeDesc {
                kind: AIRN_TY_FLOAT,
                bit_size: 16,
                vec_len: 1,
                sub_kind: 0,
                elem_type: 0,
                count: 0,
                byte_size: 2,
            },
            LirType::BF16 => TypeDesc {
                kind: AIRN_TY_FLOAT,
                bit_size: 16,
                vec_len: 1,
                sub_kind: 1,
                elem_type: 0,
                count: 0,
                byte_size: 2,
            },
            LirType::F32 => TypeDesc {
                kind: AIRN_TY_FLOAT,
                bit_size: 32,
                vec_len: 1,
                sub_kind: 0,
                elem_type: 0,
                count: 0,
                byte_size: 4,
            },
            LirType::F64 => TypeDesc {
                kind: AIRN_TY_FLOAT,
                bit_size: 64,
                vec_len: 1,
                sub_kind: 0,
                elem_type: 0,
                count: 0,
                byte_size: 8,
            },
            LirType::Vec { elem, len } => {
                let elem_type = self.intern(elem);
                let elem_bits = self.descs[elem_type as usize].bit_size;
                TypeDesc {
                    kind: AIRN_TY_VEC,
                    bit_size: elem_bits,
                    vec_len: *len,
                    sub_kind: 0,
                    elem_type,
                    count: u32::from(*len),
                    byte_size,
                }
            }
            LirType::Array { elem, len } => {
                let elem_type = self.intern(elem);
                TypeDesc {
                    kind: AIRN_TY_ARRAY,
                    bit_size: 0,
                    vec_len: 0,
                    sub_kind: 0,
                    elem_type,
                    count: *len,
                    byte_size,
                }
            }
            LirType::Struct { fields, packed } => {
                let field_ids: Vec<u32> = fields.iter().map(|f| self.intern(f)).collect();
                let start = self.struct_fields.len() as u32;
                let count = field_ids.len() as u32;
                self.struct_fields.extend(field_ids);
                TypeDesc {
                    kind: AIRN_TY_STRUCT,
                    bit_size: 0,
                    vec_len: 0,
                    sub_kind: u8::from(*packed),
                    elem_type: start,
                    count,
                    byte_size,
                }
            }
            LirType::Ptr { .. } => TypeDesc {
                kind: AIRN_TY_PTR,
                bit_size: 64,
                vec_len: 1,
                sub_kind: 0,
                elem_type: 0,
                count: 0,
                byte_size: 8,
            },
            LirType::Matrix8x8 { elem } => TypeDesc {
                kind: AIRN_TY_MATRIX8X8,
                bit_size: match elem {
                    LirMatrixElem::F32 => 32,
                    _ => 16,
                },
                vec_len: 64,
                sub_kind: match elem {
                    LirMatrixElem::F16 => 0,
                    LirMatrixElem::BF16 => 1,
                    LirMatrixElem::F32 => 2,
                },
                elem_type: 0,
                count: 64,
                byte_size,
            },
            LirType::Opaque => TypeDesc {
                kind: AIRN_TY_OPAQUE,
                bit_size: 0,
                vec_len: 0,
                sub_kind: 0,
                elem_type: 0,
                count: 0,
                byte_size: 0,
            },
        };
        let id = self.descs.len() as u32;
        self.descs.push(desc);
        self.cache.insert(key.clone(), id);
        if let Some(fk) = fast_key {
            self.ptr_cache.insert(fk, id);
        }
        id
    }
}

/// Encode a canonical [`LirProgram`] into a validated `AIRN` v1 binary blob.
pub fn encode_airn_module(
    program: &LirProgram,
    caps: &TargetCaps,
    options: &AirLowerOptions,
) -> Result<Vec<u8>, AirError> {
    if program.stage != ShaderStageKind::Compute {
        return Err(AirError::Unsupported(format!(
            "AIRN v1 emitter currently supports compute shaders only (got {:?})",
            program.stage
        )));
    }
    let mut types = TypePool::new();
    let mut consts: Vec<ConstEntry> = Vec::new();
    let void_ty = types.intern(&LirType::Void);

    // Map bindings & TG slots.
    let mut root_to_slot: HashMap<RootId, u32> = HashMap::new();
    let mut binding_mask = 0u32;
    let mut readonly_mask = 0u32;
    for b in &program.bindings {
        root_to_slot.insert(b.root, b.binding);
        if b.binding < 32 {
            binding_mask |= 1u32 << b.binding;
            if b.read_only {
                readonly_mask |= 1u32 << b.binding;
            }
        }
    }

    let mut tg_slot_roots: HashMap<u32, RootId> = HashMap::new();
    for f in &program.funcs {
        if f.is_entry {
            for p in &f.params {
                if let LirParamKind::TgSlot { slot, root } = p.kind {
                    tg_slot_roots.insert(slot, root);
                }
            }
        }
    }

    // Encode globals in deterministic slice order.
    let mut global_val_info: Vec<(LirValId, u32, PtrSpace)> =
        Vec::with_capacity(program.globals.len());
    let mut global_root_to_idx: HashMap<RootId, (u32, PtrSpace)> = HashMap::new();
    let mut enc_globals: Vec<[u32; 8]> = Vec::with_capacity(program.globals.len());
    for (gi, g) in program.globals.iter().enumerate() {
        let gty = types.intern(&g.ty);
        let init_cid = g
            .init
            .as_ref()
            .map(|init_c| add_const(&mut types, &mut consts, &g.ty, init_c));
        let mut gflags = 0u32;
        if g.atomic {
            gflags |= 1;
        }
        if init_cid.is_some() {
            gflags |= 2;
        }
        enc_globals.push([
            g.root.0,
            encode_space(g.space),
            gty,
            g.byte_size,
            g.align.max(1),
            gflags,
            init_cid.unwrap_or(AIRN_NO_SSA),
            0,
        ]);
        global_val_info.push((g.value, gi as u32, g.space));
        global_root_to_idx.insert(g.root, (gi as u32, g.space));
    }

    // Encode functions (only entry function for now; helper calls fail closed).
    let entry_func = program
        .funcs
        .iter()
        .find(|f| f.is_entry)
        .ok_or_else(|| AirError::Lower("LIR program has no entry function".to_string()))?;

    let enc_fn = encode_func(
        entry_func,
        &mut types,
        &mut consts,
        void_ty,
        options,
        &root_to_slot,
        &global_val_info,
        &global_root_to_idx,
    )?;
    let enc_funcs = vec![enc_fn];

    // Serialize payload section.
    let mut payload = Vec::with_capacity(4096);

    // 1. Entry metadata
    write_padded_str(&mut payload, &program.entry_point);
    write_u32(&mut payload, binding_mask);
    write_u32(&mut payload, readonly_mask);
    write_u32(&mut payload, program.bindings.len() as u32);
    write_u32(&mut payload, program.tg_slots.len() as u32);
    write_u32(&mut payload, program.function_constants.len() as u32);
    let tg_total_default: u32 = if program.tg_slots.is_empty() {
        0
    } else {
        let sum: u32 = program
            .tg_slots
            .iter()
            .fold(0u32, |a, s| a.saturating_add(s.alloc_bytes));
        let cap = options.effective_max_workgroup_memory();
        sum.clamp(1024, cap.max(1024))
            .checked_next_power_of_two()
            .unwrap_or(cap)
            .min(cap.max(1024))
    };
    write_u32(&mut payload, tg_total_default);
    let pm_code = match program.pointer_model {
        PointerModel::Bindful => 0,
        PointerModel::Physical64 => 1,
        PointerModel::Physical2x32 => 2,
    };
    write_u32(&mut payload, pm_code);
    write_u32(&mut payload, 0);

    for b in &program.bindings {
        let mut bflags = 0u32;
        if b.read_only {
            bflags |= 1;
        }
        if b.atomic {
            bflags |= 2;
        }
        if b.space == PtrSpace::Constant {
            bflags |= 4;
        }
        let ek = match b.elem_kind {
            StorageElemKind::U32 => 0,
            StorageElemKind::Vec2U32 => 1,
            StorageElemKind::Vec4U32 => 2,
            StorageElemKind::F16 => 3,
        };
        write_u32(&mut payload, b.root.0);
        write_u32(&mut payload, b.binding);
        write_u32(&mut payload, bflags);
        write_u32(&mut payload, ek);
    }

    for s in &program.tg_slots {
        let rid = tg_slot_roots.get(&s.slot).map_or(0, |r| r.0);
        write_u32(&mut payload, rid);
        write_u32(&mut payload, s.slot);
        write_u32(&mut payload, s.elem_size);
        write_u32(&mut payload, s.elem_align.max(1));
        write_u32(&mut payload, s.alloc_bytes);
        write_u32(&mut payload, u32::from(s.atomic));
    }

    for &fc_id in &program.function_constants {
        write_u32(&mut payload, fc_id);
    }

    // 2. Type table
    for td in &types.descs {
        payload.push(td.kind);
        payload.push(td.bit_size);
        payload.push(td.vec_len);
        payload.push(td.sub_kind);
        write_u32(&mut payload, td.elem_type);
        write_u32(&mut payload, td.count);
        write_u32(&mut payload, td.byte_size);
    }
    write_u32(&mut payload, types.struct_fields.len() as u32);
    for &sf in &types.struct_fields {
        write_u32(&mut payload, sf);
    }

    // 3. Constant table
    for c in &consts {
        write_u32(&mut payload, c.type_id);
        write_u32(&mut payload, c.kind);
        write_u64(&mut payload, c.val_lo);
        write_u64(&mut payload, c.val_hi_or_len);
        if c.kind == AIRN_CONST_DATA_BYTES {
            payload.extend_from_slice(&c.data);
            pad_to_4(&mut payload);
        }
    }

    // 4. Global table
    for g in &enc_globals {
        for &w in g {
            write_u32(&mut payload, w);
        }
    }

    // 5. Functions
    for f in &enc_funcs {
        write_padded_str(&mut payload, &f.name);
        write_u32(&mut payload, u32::from(f.is_entry));
        write_u32(&mut payload, f.ret_type);
        write_u32(&mut payload, f.params.len() as u32);
        write_u32(&mut payload, f.num_ssa_defs);
        write_u32(&mut payload, f.locals.len() as u32);
        write_u32(&mut payload, f.insts.len() as u32);
        write_u32(&mut payload, f.phis.len() as u32);

        for p in &f.params {
            for &w in p {
                write_u32(&mut payload, w);
            }
        }
        for l in &f.locals {
            for &w in l {
                write_u32(&mut payload, w);
            }
        }
        for ph in &f.phis {
            write_u32(&mut payload, ph[0]);
            write_u32(&mut payload, ph[1]);
        }
        for inst in &f.insts {
            let op_sub = (u32::from(inst.subop) << 16) | u32::from(inst.opcode);
            write_u32(&mut payload, op_sub);
            write_u32(&mut payload, inst.result_ssa);
            write_u32(&mut payload, inst.type_id);
            write_u32(&mut payload, inst.extra.len() as u32);
            for &ew in &inst.extra {
                write_u32(&mut payload, ew);
            }
        }
    }
    pad_to_4(&mut payload);

    // Build 64-byte header
    let mut flags = 0u32;
    if caps.has_int64 {
        flags |= AIRN_FLAG_HAS_INT64;
    }
    if caps.has_float16 {
        flags |= AIRN_FLAG_HAS_FLOAT16;
    }
    if caps.has_storage_16bit {
        flags |= AIRN_FLAG_HAS_STORAGE_16BIT;
    }
    if caps.has_storage_8bit {
        flags |= AIRN_FLAG_HAS_STORAGE_8BIT;
    }
    if caps.subgroup_ops != 0 {
        flags |= AIRN_FLAG_HAS_SUBGROUPS;
    }
    if !program.tg_slots.is_empty() {
        flags |= AIRN_FLAG_HAS_DYN_TG;
    }

    let crc = crc32_ieee(&payload);
    let stage = match program.stage {
        ShaderStageKind::Vertex => AIRN_STAGE_VERTEX,
        ShaderStageKind::Fragment => AIRN_STAGE_FRAGMENT,
        ShaderStageKind::Compute => AIRN_STAGE_COMPUTE,
    };
    let wg = [
        program.workgroup_size[0].max(1),
        program.workgroup_size[1].max(1),
        program.workgroup_size[2].max(1),
    ];

    let mut ls_base = caps.effective_local_size_spec_id_base();
    if ls_base != 0
        && program
            .function_constants
            .iter()
            .any(|&fc| fc >= ls_base && fc <= ls_base.saturating_add(3))
    {
        let max_fc = program
            .function_constants
            .iter()
            .copied()
            .max()
            .unwrap_or(ls_base);
        ls_base = max_fc.saturating_add(1);
    }

    let mut out = Vec::with_capacity(64 + payload.len());
    write_u32(&mut out, AIRN_MAGIC);
    write_u32(&mut out, AIRN_SPV_COMPAT_VERSION);
    write_u32(&mut out, AIRN_VERSION);
    write_u32(&mut out, flags);
    write_u32(&mut out, payload.len() as u32);
    write_u32(&mut out, crc);
    write_u32(&mut out, AIRN_ROOT_BLOCK_VERSION);
    write_u32(&mut out, stage);
    write_u32(&mut out, wg[0]);
    write_u32(&mut out, wg[1]);
    write_u32(&mut out, wg[2]);
    write_u32(&mut out, ls_base);
    write_u32(&mut out, types.descs.len() as u32);
    write_u32(&mut out, consts.len() as u32);
    write_u32(&mut out, enc_globals.len() as u32);
    write_u32(&mut out, enc_funcs.len() as u32);
    out.extend_from_slice(&payload);
    Ok(out)
}
