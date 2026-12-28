// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Strict bounds-checked `AIRN` v1 binary decoder and verifier.

use air2_core::error::AirError;

use crate::format::{
    crc32_ieee, AIRN_CONST_DATA_BYTES, AIRN_CONST_GLOBAL_ADDR, AIRN_FLAGS_ALL, AIRN_HEADER_BYTES,
    AIRN_MAGIC, AIRN_MAX_BINDINGS, AIRN_MAX_BLOB_BYTES, AIRN_MAX_CFG_DEPTH, AIRN_MAX_CONSTS,
    AIRN_MAX_CONST_DATA_BYTES, AIRN_MAX_EXTRA_WORDS, AIRN_MAX_FUNCS, AIRN_MAX_FUNC_CONSTS,
    AIRN_MAX_GLOBALS, AIRN_MAX_INSTS, AIRN_MAX_LOCALS, AIRN_MAX_NAME_LEN, AIRN_MAX_PARAMS,
    AIRN_MAX_PHIS, AIRN_MAX_SSA_DEFS, AIRN_MAX_STRUCT_FIELDS, AIRN_MAX_TG_SLOTS, AIRN_MAX_TYPES,
    AIRN_MAX_WORKGROUP_DIM, AIRN_NO_SSA, AIRN_OP_ALLOCA, AIRN_OP_ATOMIC_CAS, AIRN_OP_ATOMIC_RMW, AIRN_OP_BARRIER,
    AIRN_OP_BINOP, AIRN_OP_BREAK, AIRN_OP_CAST, AIRN_OP_CMP, AIRN_OP_CONST, AIRN_OP_CONTINUE,
    AIRN_OP_ELSE, AIRN_OP_EXTRACT_ELEM, AIRN_OP_EXTRACT_VAL, AIRN_OP_FENCE, AIRN_OP_FREEZE,
    AIRN_OP_GEP, AIRN_OP_GLOBAL_ADDR, AIRN_OP_IF_BEGIN, AIRN_OP_IF_END, AIRN_OP_INSERT_ELEM,
    AIRN_OP_INSERT_VAL, AIRN_OP_LOAD, AIRN_OP_LOOP_BEGIN, AIRN_OP_LOOP_END, AIRN_OP_MATH,
    AIRN_OP_MAX, AIRN_OP_MEMCOPY, AIRN_OP_MEMSET, AIRN_OP_PHI_READ, AIRN_OP_PHI_WRITE,
    AIRN_OP_READ_BUILTIN, AIRN_OP_READ_FUNC_CONST, AIRN_OP_RETURN, AIRN_OP_SELECT,
    AIRN_OP_SHUFFLE_VEC, AIRN_OP_STORE, AIRN_OP_SUBGROUP, AIRN_OP_SWITCH_BEGIN,
    AIRN_OP_SWITCH_CASE, AIRN_OP_SWITCH_DEFAULT, AIRN_OP_SWITCH_END, AIRN_OP_UNOP,
    AIRN_OP_UNREACHABLE, AIRN_ROOT_BLOCK_VERSION, AIRN_SPV_COMPAT_VERSION, AIRN_STAGE_COMPUTE,
    AIRN_TY_ARRAY, AIRN_TY_BOOL, AIRN_TY_FLOAT, AIRN_TY_MATRIX8X8, AIRN_TY_OPAQUE, AIRN_TY_PTR,
    AIRN_TY_SINT, AIRN_TY_STRUCT, AIRN_TY_UINT, AIRN_TY_VEC, AIRN_TY_VOID, AIRN_VERSION,
};

fn validate_type_shape(kind: u8, bit_size: u8, vec_len: u8, byte_size: u32) -> bool {
    match kind {
        AIRN_TY_VOID | AIRN_TY_OPAQUE => bit_size == 0 && vec_len == 0 && byte_size == 0,
        AIRN_TY_ARRAY | AIRN_TY_STRUCT => bit_size == 0 && vec_len == 0,
        AIRN_TY_BOOL => bit_size == 1 && vec_len == 1 && byte_size == 1,
        AIRN_TY_UINT | AIRN_TY_SINT => {
            matches!(bit_size, 8 | 16 | 32 | 64)
                && vec_len == 1
                && byte_size == u32::from(bit_size) / 8
        }
        AIRN_TY_FLOAT => {
            matches!(bit_size, 16 | 32 | 64)
                && vec_len == 1
                && byte_size == u32::from(bit_size) / 8
        }
        AIRN_TY_VEC => {
            let eb = u32::from(bit_size).div_ceil(8).max(1);
            let alloc_len = if vec_len == 3 { 4 } else { u32::from(vec_len) };
            matches!(bit_size, 1 | 8 | 16 | 32 | 64)
                && matches!(vec_len, 2 | 3 | 4 | 8 | 16)
                && byte_size == eb * alloc_len
        }
        AIRN_TY_PTR => bit_size == 64 && vec_len == 1 && byte_size == 8,
        AIRN_TY_MATRIX8X8 => {
            matches!(bit_size, 16 | 32)
                && vec_len == 64
                && byte_size == 64 * (u32::from(bit_size) / 8)
        }
        _ => false,
    }
}

/// Verified summary decoded from an `AIRN` v1 binary blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AirnSummary {
    pub entry_point: String,
    pub flags: u32,
    pub stage: u32,
    pub workgroup_size: [u32; 3],
    pub local_size_spec_id_base: u32,
    pub binding_mask: u32,
    pub readonly_mask: u32,
    pub num_bindings: u32,
    pub num_tg_slots: u32,
    pub num_types: u32,
    pub num_consts: u32,
    pub num_globals: u32,
    pub num_funcs: u32,
    pub total_insts: u32,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], AirError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| AirError::InvalidInput("AIRN cursor overflow".to_string()))?;
        if end > self.data.len() {
            return Err(AirError::InvalidInput(format!(
                "AIRN truncated read of {n} bytes at offset {}",
                self.pos
            )));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u32(&mut self) -> Result<u32, AirError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, AirError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn skip_pad4(&mut self) -> Result<(), AirError> {
        let rem = self.pos & 3;
        if rem != 0 {
            let _ = self.read_bytes(4 - rem)?;
        }
        Ok(())
    }

    fn read_padded_str(&mut self) -> Result<String, AirError> {
        let len = self.read_u32()? as usize;
        if len == 0 || len > AIRN_MAX_NAME_LEN {
            return Err(AirError::InvalidInput(format!(
                "AIRN invalid name length {len}"
            )));
        }
        let bytes = self.read_bytes(len)?;
        self.skip_pad4()?;
        let s = std::str::from_utf8(bytes)
            .map_err(|_| AirError::InvalidInput("AIRN name is not valid UTF-8".to_string()))?;
        Ok(s.to_string())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CfgFrame {
    If { seen_else: bool },
    Loop,
    Switch { seen_default: bool },
}

/// Strictly decode and verify every header field, CRC-32, table bound, SSA def-before-use,
/// type index, and structured CFG nesting invariant of an `AIRN` v1 binary blob.
pub fn validate_airn(blob: &[u8]) -> Result<AirnSummary, AirError> {
    if blob.len() < AIRN_HEADER_BYTES || blob.len() > AIRN_MAX_BLOB_BYTES {
        return Err(AirError::InvalidInput(format!(
            "AIRN blob length {} out of valid range",
            blob.len()
        )));
    }
    if (blob.len() & 3) != 0 {
        return Err(AirError::InvalidInput(
            "AIRN blob length must be 4-byte aligned".to_string(),
        ));
    }

    let mut cur = Cursor::new(blob);
    let magic = cur.read_u32()?;
    let spv_ver = cur.read_u32()?;
    let airn_ver = cur.read_u32()?;
    let flags = cur.read_u32()?;
    let payload_bytes = cur.read_u32()? as usize;
    let expected_crc = cur.read_u32()?;
    let rb_ver = cur.read_u32()?;
    let stage = cur.read_u32()?;
    let wg_x = cur.read_u32()?;
    let wg_y = cur.read_u32()?;
    let wg_z = cur.read_u32()?;
    let spec_id_base = cur.read_u32()?;
    let num_types = cur.read_u32()?;
    let num_consts = cur.read_u32()?;
    let num_globals = cur.read_u32()?;
    let num_funcs = cur.read_u32()?;

    if magic != AIRN_MAGIC {
        return Err(AirError::InvalidInput(format!(
            "AIRN bad magic 0x{magic:08x}"
        )));
    }
    if spv_ver != AIRN_SPV_COMPAT_VERSION {
        return Err(AirError::InvalidInput(format!(
            "AIRN bad SPIR-V compat version 0x{spv_ver:08x}"
        )));
    }
    if airn_ver != AIRN_VERSION {
        return Err(AirError::InvalidInput(format!(
            "AIRN unsupported version {airn_ver}"
        )));
    }
    if rb_ver != AIRN_ROOT_BLOCK_VERSION {
        return Err(AirError::InvalidInput(format!(
            "AIRN unsupported Root Block version {rb_ver}"
        )));
    }
    if (flags & !AIRN_FLAGS_ALL) != 0 {
        return Err(AirError::InvalidInput(format!(
            "AIRN unknown header flags 0x{flags:08x}"
        )));
    }
    if stage > AIRN_STAGE_COMPUTE {
        return Err(AirError::InvalidInput(format!("AIRN invalid stage {stage}")));
    }
    if stage == AIRN_STAGE_COMPUTE
        && (wg_x == 0
            || wg_y == 0
            || wg_z == 0
            || wg_x > AIRN_MAX_WORKGROUP_DIM
            || wg_y > AIRN_MAX_WORKGROUP_DIM
            || wg_z > AIRN_MAX_WORKGROUP_DIM
            || wg_x
                .checked_mul(wg_y)
                .and_then(|p| p.checked_mul(wg_z))
                .is_none_or(|tot| tot > AIRN_MAX_WORKGROUP_DIM))
    {
        return Err(AirError::InvalidInput(
            "AIRN compute workgroup_size out of valid range".to_string(),
        ));
    }
    if AIRN_HEADER_BYTES.checked_add(payload_bytes) != Some(blob.len()) {
        return Err(AirError::InvalidInput(format!(
            "AIRN payload_bytes {payload_bytes} does not match blob length {}",
            blob.len()
        )));
    }
    let actual_crc = crc32_ieee(&blob[AIRN_HEADER_BYTES..]);
    if actual_crc != expected_crc {
        return Err(AirError::InvalidInput(format!(
            "AIRN CRC-32 mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
        )));
    }

    if num_types == 0 || num_types > AIRN_MAX_TYPES {
        return Err(AirError::InvalidInput(format!(
            "AIRN num_types {num_types} out of range"
        )));
    }
    if num_consts > AIRN_MAX_CONSTS {
        return Err(AirError::InvalidInput(format!(
            "AIRN num_consts {num_consts} out of range"
        )));
    }
    if num_globals > AIRN_MAX_GLOBALS {
        return Err(AirError::InvalidInput(format!(
            "AIRN num_globals {num_globals} out of range"
        )));
    }
    if num_funcs == 0 || num_funcs > AIRN_MAX_FUNCS {
        return Err(AirError::InvalidInput(format!(
            "AIRN num_funcs {num_funcs} out of range"
        )));
    }

    // 1. Metadata
    let entry_point = cur.read_padded_str()?;
    let binding_mask = cur.read_u32()?;
    let readonly_mask = cur.read_u32()?;
    let num_bindings = cur.read_u32()?;
    let num_tg_slots = cur.read_u32()?;
    let num_func_consts = cur.read_u32()?;
    let _tg_total_default = cur.read_u32()?;
    let pointer_model = cur.read_u32()?;
    let _reserved = cur.read_u32()?;
    if num_bindings > AIRN_MAX_BINDINGS
        || num_tg_slots > AIRN_MAX_TG_SLOTS
        || num_func_consts > AIRN_MAX_FUNC_CONSTS
        || pointer_model > 2
    {
        return Err(AirError::InvalidInput(
            "AIRN metadata counts exceed hard limits".to_string(),
        ));
    }
    for _ in 0..num_bindings {
        let _root_id = cur.read_u32()?;
        let slot = cur.read_u32()?;
        let _bflags = cur.read_u32()?;
        let _ek = cur.read_u32()?;
        if slot >= AIRN_MAX_BINDINGS {
            return Err(AirError::InvalidInput(format!(
                "AIRN binding slot {slot} out of range"
            )));
        }
    }
    for _ in 0..num_tg_slots {
        let _root_id = cur.read_u32()?;
        let slot = cur.read_u32()?;
        let _elem_size = cur.read_u32()?;
        let elem_align = cur.read_u32()?;
        let _alloc_bytes = cur.read_u32()?;
        let _flags = cur.read_u32()?;
        if slot >= AIRN_MAX_TG_SLOTS || elem_align == 0 || !elem_align.is_power_of_two() {
            return Err(AirError::InvalidInput(
                "AIRN invalid TG slot metadata".to_string(),
            ));
        }
    }
    for _ in 0..num_func_consts {
        let _fc = cur.read_u32()?;
    }

    // 2. Type table
    let mut type_kinds: Vec<u8> = Vec::with_capacity(num_types as usize);
    let mut struct_refs = Vec::new();
    for tid in 0..num_types {
        let hdr = cur.read_bytes(4)?;
        let kind = hdr[0];
        let bit_size = hdr[1];
        let vec_len = hdr[2];
        let elem_type = cur.read_u32()?;
        let count = cur.read_u32()?;
        let byte_size = cur.read_u32()?;
        if kind > AIRN_TY_OPAQUE || !validate_type_shape(kind, bit_size, vec_len, byte_size) {
            return Err(AirError::InvalidInput(format!(
                "AIRN invalid type descriptor (kind={kind}, bits={bit_size}, len={vec_len}, bytes={byte_size}) at type {tid}"
            )));
        }
        type_kinds.push(kind);
        if (kind == AIRN_TY_VEC || kind == AIRN_TY_ARRAY) && elem_type >= tid {
            return Err(AirError::InvalidInput(format!(
                "AIRN cyclic/OOB element type {elem_type} at type {tid}"
            )));
        }
        if kind == AIRN_TY_STRUCT {
            struct_refs.push((elem_type, count));
        }
    }
    let num_struct_fields = cur.read_u32()?;
    if num_struct_fields > AIRN_MAX_STRUCT_FIELDS {
        return Err(AirError::InvalidInput(
            "AIRN struct field table exceeds cap".to_string(),
        ));
    }
    for _ in 0..num_struct_fields {
        let ft = cur.read_u32()?;
        if ft >= num_types {
            return Err(AirError::InvalidInput(format!(
                "AIRN OOB struct field type {ft}"
            )));
        }
    }
    for (start, count) in struct_refs {
        let end = start
            .checked_add(count)
            .ok_or_else(|| AirError::InvalidInput("AIRN struct field slice overflow".to_string()))?;
        if end > num_struct_fields {
            return Err(AirError::InvalidInput(
                "AIRN struct field slice OOB".to_string(),
            ));
        }
    }

    // 3. Constant table
    for cid in 0..num_consts {
        let type_id = cur.read_u32()?;
        let kind = cur.read_u32()?;
        let _val_lo = cur.read_u64()?;
        let val_hi = cur.read_u64()?;
        if type_id >= num_types || kind > AIRN_CONST_GLOBAL_ADDR {
            return Err(AirError::InvalidInput(format!(
                "AIRN invalid constant {cid} (type={type_id}, kind={kind})"
            )));
        }
        if kind == AIRN_CONST_DATA_BYTES {
            let len = usize::try_from(val_hi)
                .map_err(|_| AirError::InvalidInput("AIRN const data len overflow".to_string()))?;
            if len > AIRN_MAX_CONST_DATA_BYTES {
                return Err(AirError::InvalidInput(format!(
                    "AIRN const data length {len} exceeds cap"
                )));
            }
            let _ = cur.read_bytes(len)?;
            cur.skip_pad4()?;
        }
    }

    // 4. Globals
    for gid in 0..num_globals {
        let _root_id = cur.read_u32()?;
        let _space = cur.read_u32()?;
        let type_id = cur.read_u32()?;
        let _byte_size = cur.read_u32()?;
        let align = cur.read_u32()?;
        let gflags = cur.read_u32()?;
        let init_cid = cur.read_u32()?;
        let _res = cur.read_u32()?;
        if type_id >= num_types || align == 0 || !align.is_power_of_two() {
            return Err(AirError::InvalidInput(format!(
                "AIRN invalid global {gid}"
            )));
        }
        if (gflags & 2) != 0 && init_cid >= num_consts {
            return Err(AirError::InvalidInput(format!(
                "AIRN global {gid} init_const_id {init_cid} OOB"
            )));
        }
    }

    // 5. Functions
    let mut total_insts = 0u32;
    let mut has_entry = false;
    for _ in 0..num_funcs {
        let _fname = cur.read_padded_str()?;
        let fflags = cur.read_u32()?;
        let ret_type = cur.read_u32()?;
        let num_params = cur.read_u32()?;
        let num_ssa_defs = cur.read_u32()?;
        let num_locals = cur.read_u32()?;
        let num_insts = cur.read_u32()?;
        let num_phis = cur.read_u32()?;
        if (fflags & 1) != 0 {
            has_entry = true;
        }
        if ret_type >= num_types
            || num_params > AIRN_MAX_PARAMS
            || num_ssa_defs > AIRN_MAX_SSA_DEFS
            || num_locals > AIRN_MAX_LOCALS
            || num_insts > AIRN_MAX_INSTS
            || num_phis > AIRN_MAX_PHIS
        {
            return Err(AirError::InvalidInput(
                "AIRN function header exceeds caps".to_string(),
            ));
        }

        let mut defined = vec![false; num_ssa_defs as usize];
        let mut ssa_scope = vec![0u32; num_ssa_defs as usize];
        let mut ssa_type = vec![0u32; num_ssa_defs as usize];
        let mut phi_type = vec![0u32; num_phis as usize];
        for _ in 0..num_params {
            let ssa = cur.read_u32()?;
            let pty = cur.read_u32()?;
            let pkind = cur.read_u32()?;
            let _arg0 = cur.read_u32()?;
            let _arg1 = cur.read_u32()?;
            if ssa >= num_ssa_defs || pty >= num_types || pkind > 4 {
                return Err(AirError::InvalidInput("AIRN invalid param".to_string()));
            }
            if defined[ssa as usize] {
                return Err(AirError::InvalidInput(format!(
                    "AIRN duplicate param SSA def {ssa}"
                )));
            }
            defined[ssa as usize] = true;
            ssa_scope[ssa as usize] = 0;
            ssa_type[ssa as usize] = pty;
        }
        for li in 0..num_locals {
            let lid = cur.read_u32()?;
            let ety = cur.read_u32()?;
            let _cnt = cur.read_u32()?;
            let _bsz = cur.read_u32()?;
            if lid != li || ety >= num_types {
                return Err(AirError::InvalidInput("AIRN invalid local".to_string()));
            }
        }
        for pi in 0..num_phis {
            let pid = cur.read_u32()?;
            let pty = cur.read_u32()?;
            if pid != pi || pty >= num_types {
                return Err(AirError::InvalidInput("AIRN invalid phi decl".to_string()));
            }
            phi_type[pi as usize] = pty;
        }

        let mut cfg_stack: Vec<CfgFrame> = Vec::new();
        let mut scope_stack: Vec<u32> = vec![0];
        let mut next_scope_id = 1u32;
        for _ in 0..num_insts {
            let op_sub = cur.read_u32()?;
            let opcode = (op_sub & 0xFFFF) as u16;
            let result_ssa = cur.read_u32()?;
            let type_id = cur.read_u32()?;
            let num_extra = cur.read_u32()?;
            if opcode == 0 || opcode > AIRN_OP_MAX || type_id >= num_types || num_extra > AIRN_MAX_EXTRA_WORDS {
                return Err(AirError::InvalidInput(format!(
                    "AIRN invalid instruction (op={opcode}, ty={type_id}, extra={num_extra})"
                )));
            }
            let mut extra = Vec::with_capacity(num_extra as usize);
            for _ in 0..num_extra {
                extra.push(cur.read_u32()?);
            }

            let check_ssa = |id: u32, defs: &[bool]| -> Result<(), AirError> {
                if (id as usize) >= defs.len()
                    || !defs[id as usize]
                    || !scope_stack.contains(&ssa_scope[id as usize])
                {
                    return Err(AirError::InvalidInput(format!(
                        "AIRN SSA use-before-def, non-dominating scope, or OOB %{id}"
                    )));
                }
                Ok(())
            };

            match opcode {
                AIRN_OP_CONST => {
                    if extra.len() != 1 || extra[0] >= num_consts {
                        return Err(AirError::InvalidInput("AIRN bad CONST".to_string()));
                    }
                }
                AIRN_OP_ALLOCA => {
                    if extra.len() != 1 || extra[0] >= num_locals {
                        return Err(AirError::InvalidInput("AIRN bad ALLOCA".to_string()));
                    }
                }
                AIRN_OP_GLOBAL_ADDR => {
                    if extra.len() != 1 || extra[0] >= num_globals {
                        return Err(AirError::InvalidInput("AIRN bad GLOBAL_ADDR".to_string()));
                    }
                }
                AIRN_OP_BINOP | AIRN_OP_CMP | AIRN_OP_EXTRACT_ELEM => {
                    if extra.len() != 2 {
                        return Err(AirError::InvalidInput("AIRN bad binary op".to_string()));
                    }
                    check_ssa(extra[0], &defined)?;
                    check_ssa(extra[1], &defined)?;
                }
                AIRN_OP_UNOP | AIRN_OP_CAST | AIRN_OP_FREEZE => {
                    if extra.len() != 1 {
                        return Err(AirError::InvalidInput("AIRN bad unary op".to_string()));
                    }
                    check_ssa(extra[0], &defined)?;
                }
                AIRN_OP_SELECT | AIRN_OP_INSERT_ELEM | AIRN_OP_SHUFFLE_VEC => {
                    if extra.len() != 3 {
                        return Err(AirError::InvalidInput("AIRN bad ternary op".to_string()));
                    }
                    check_ssa(extra[0], &defined)?;
                    check_ssa(extra[1], &defined)?;
                    check_ssa(extra[2], &defined)?;
                }
                AIRN_OP_LOAD => {
                    if extra.len() != 7 {
                        return Err(AirError::InvalidInput("AIRN bad LOAD".to_string()));
                    }
                    check_ssa(extra[0], &defined)?;
                    if type_kinds[ssa_type[extra[0] as usize] as usize] != AIRN_TY_PTR {
                        return Err(AirError::InvalidInput("AIRN LOAD base is not ptr".to_string()));
                    }
                    if extra[4] == 0 || !extra[4].is_power_of_two() || extra[5] >= extra[4] {
                        return Err(AirError::InvalidInput("AIRN bad LOAD alignment".to_string()));
                    }
                }
                AIRN_OP_STORE | AIRN_OP_ATOMIC_RMW => {
                    if extra.len() != 8 {
                        return Err(AirError::InvalidInput("AIRN bad STORE/RMW".to_string()));
                    }
                    check_ssa(extra[0], &defined)?;
                    check_ssa(extra[1], &defined)?;
                    if type_kinds[ssa_type[extra[0] as usize] as usize] != AIRN_TY_PTR {
                        return Err(AirError::InvalidInput("AIRN STORE/RMW base is not ptr".to_string()));
                    }
                    if extra[5] == 0 || !extra[5].is_power_of_two() || extra[6] >= extra[5] {
                        return Err(AirError::InvalidInput("AIRN bad STORE/RMW alignment".to_string()));
                    }
                }
                AIRN_OP_ATOMIC_CAS => {
                    if extra.len() != 8 {
                        return Err(AirError::InvalidInput("AIRN bad ATOMIC_CAS".to_string()));
                    }
                    check_ssa(extra[0], &defined)?;
                    check_ssa(extra[1], &defined)?;
                    check_ssa(extra[2], &defined)?;
                    if type_kinds[ssa_type[extra[0] as usize] as usize] != AIRN_TY_PTR
                        || type_kinds[ssa_type[extra[1] as usize] as usize] != AIRN_TY_PTR
                    {
                        return Err(AirError::InvalidInput("AIRN CAS ptr operand is not ptr".to_string()));
                    }
                    if extra[6] == 0 || !extra[6].is_power_of_two() || extra[7] >= extra[6] {
                        return Err(AirError::InvalidInput("AIRN bad CAS alignment".to_string()));
                    }
                }
                AIRN_OP_GEP => {
                    if extra.len() < 3 || extra[1] >= num_types {
                        return Err(AirError::InvalidInput("AIRN bad GEP".to_string()));
                    }
                    check_ssa(extra[0], &defined)?;
                    if type_kinds[ssa_type[extra[0] as usize] as usize] != AIRN_TY_PTR {
                        return Err(AirError::InvalidInput("AIRN GEP base is not ptr".to_string()));
                    }
                    for &idx in &extra[3..] {
                        check_ssa(idx, &defined)?;
                    }
                }
                AIRN_OP_EXTRACT_VAL => {
                    if extra.len() < 2 {
                        return Err(AirError::InvalidInput("AIRN bad EXTRACT_VAL".to_string()));
                    }
                    check_ssa(extra[0], &defined)?;
                }
                AIRN_OP_INSERT_VAL => {
                    if extra.len() < 3 {
                        return Err(AirError::InvalidInput("AIRN bad INSERT_VAL".to_string()));
                    }
                    check_ssa(extra[0], &defined)?;
                    check_ssa(extra[1], &defined)?;
                }
                AIRN_OP_MATH => {
                    if extra.is_empty() || extra.len() > 3 {
                        return Err(AirError::InvalidInput("AIRN bad MATH".to_string()));
                    }
                    for &a in &extra {
                        check_ssa(a, &defined)?;
                    }
                }
                AIRN_OP_BARRIER => {
                    if extra.len() != 2 {
                        return Err(AirError::InvalidInput("AIRN bad BARRIER".to_string()));
                    }
                    if extra[0] == 1 {
                        check_ssa(extra[1], &defined)?;
                    } else if extra[0] != 0 {
                        return Err(AirError::InvalidInput("AIRN bad BARRIER flags kind".to_string()));
                    }
                }
                AIRN_OP_SUBGROUP => {
                    if extra.len() < 2 || extra[0] > 1 {
                        return Err(AirError::InvalidInput("AIRN bad SUBGROUP".to_string()));
                    }
                    for &a in &extra[1..] {
                        check_ssa(a, &defined)?;
                    }
                }
                AIRN_OP_READ_BUILTIN | AIRN_OP_READ_FUNC_CONST => {
                    if extra.len() != 1 {
                        return Err(AirError::InvalidInput("AIRN bad READ_BUILTIN/FC".to_string()));
                    }
                }
                AIRN_OP_MEMCOPY => {
                    if extra.len() != 4 {
                        return Err(AirError::InvalidInput("AIRN bad MEMCOPY".to_string()));
                    }
                    check_ssa(extra[0], &defined)?;
                    check_ssa(extra[1], &defined)?;
                    if type_kinds[ssa_type[extra[0] as usize] as usize] != AIRN_TY_PTR
                        || type_kinds[ssa_type[extra[1] as usize] as usize] != AIRN_TY_PTR
                    {
                        return Err(AirError::InvalidInput("AIRN MEMCOPY operand is not ptr".to_string()));
                    }
                }
                AIRN_OP_MEMSET => {
                    if extra.len() != 3 {
                        return Err(AirError::InvalidInput("AIRN bad MEMSET".to_string()));
                    }
                    check_ssa(extra[0], &defined)?;
                    check_ssa(extra[1], &defined)?;
                    if type_kinds[ssa_type[extra[0] as usize] as usize] != AIRN_TY_PTR {
                        return Err(AirError::InvalidInput("AIRN MEMSET dst is not ptr".to_string()));
                    }
                }
                AIRN_OP_PHI_READ => {
                    if extra.len() != 1 || extra[0] >= num_phis {
                        return Err(AirError::InvalidInput("AIRN bad PHI_READ".to_string()));
                    }
                    if phi_type[extra[0] as usize] != type_id {
                        return Err(AirError::InvalidInput("AIRN PHI_READ type mismatch".to_string()));
                    }
                }
                AIRN_OP_PHI_WRITE => {
                    if extra.len() != 2 || extra[0] >= num_phis {
                        return Err(AirError::InvalidInput("AIRN bad PHI_WRITE".to_string()));
                    }
                    check_ssa(extra[1], &defined)?;
                    if ssa_type[extra[1] as usize] != phi_type[extra[0] as usize] {
                        return Err(AirError::InvalidInput("AIRN PHI_WRITE type mismatch".to_string()));
                    }
                }
                AIRN_OP_IF_BEGIN => {
                    if extra.len() != 1 || cfg_stack.len() >= AIRN_MAX_CFG_DEPTH {
                        return Err(AirError::InvalidInput("AIRN bad IF_BEGIN".to_string()));
                    }
                    check_ssa(extra[0], &defined)?;
                    let ck = type_kinds[ssa_type[extra[0] as usize] as usize];
                    if ck != AIRN_TY_BOOL && ck != AIRN_TY_UINT && ck != AIRN_TY_SINT {
                        return Err(AirError::InvalidInput("AIRN IF_BEGIN cond is not bool/int".to_string()));
                    }
                    cfg_stack.push(CfgFrame::If { seen_else: false });
                    scope_stack.push(next_scope_id);
                    next_scope_id = next_scope_id.wrapping_add(1);
                }
                AIRN_OP_ELSE => {
                    match cfg_stack.last_mut() {
                        Some(CfgFrame::If { seen_else }) if !*seen_else => {
                            *seen_else = true;
                            if let Some(top) = scope_stack.last_mut() {
                                *top = next_scope_id;
                                next_scope_id = next_scope_id.wrapping_add(1);
                            }
                        }
                        _ => return Err(AirError::InvalidInput("AIRN unexpected ELSE".to_string())),
                    }
                }
                AIRN_OP_IF_END => {
                    if !matches!(cfg_stack.pop(), Some(CfgFrame::If { .. })) {
                        return Err(AirError::InvalidInput("AIRN unmatched IF_END".to_string()));
                    }
                    scope_stack.pop();
                }
                AIRN_OP_LOOP_BEGIN => {
                    if cfg_stack.len() >= AIRN_MAX_CFG_DEPTH {
                        return Err(AirError::InvalidInput("AIRN CFG depth exceeded".to_string()));
                    }
                    cfg_stack.push(CfgFrame::Loop);
                    scope_stack.push(next_scope_id);
                    next_scope_id = next_scope_id.wrapping_add(1);
                }
                AIRN_OP_LOOP_END => {
                    if !matches!(cfg_stack.pop(), Some(CfgFrame::Loop)) {
                        return Err(AirError::InvalidInput("AIRN unmatched LOOP_END".to_string()));
                    }
                    scope_stack.pop();
                }
                AIRN_OP_SWITCH_BEGIN => {
                    if extra.len() != 1 || cfg_stack.len() >= AIRN_MAX_CFG_DEPTH {
                        return Err(AirError::InvalidInput("AIRN bad SWITCH_BEGIN".to_string()));
                    }
                    check_ssa(extra[0], &defined)?;
                    let ck = type_kinds[ssa_type[extra[0] as usize] as usize];
                    if ck != AIRN_TY_BOOL && ck != AIRN_TY_UINT && ck != AIRN_TY_SINT {
                        return Err(AirError::InvalidInput("AIRN SWITCH_BEGIN cond is not bool/int".to_string()));
                    }
                    cfg_stack.push(CfgFrame::Switch {
                        seen_default: false,
                    });
                    scope_stack.push(next_scope_id);
                    next_scope_id = next_scope_id.wrapping_add(1);
                }
                AIRN_OP_SWITCH_CASE => {
                    if !matches!(cfg_stack.last(), Some(CfgFrame::Switch { .. }))
                        || extra.is_empty()
                        || (extra.len() & 1) != 0
                    {
                        return Err(AirError::InvalidInput("AIRN bad SWITCH_CASE".to_string()));
                    }
                    if let Some(top) = scope_stack.last_mut() {
                        *top = next_scope_id;
                        next_scope_id = next_scope_id.wrapping_add(1);
                    }
                }
                AIRN_OP_SWITCH_DEFAULT => match cfg_stack.last_mut() {
                    Some(CfgFrame::Switch { seen_default }) if !*seen_default => {
                        *seen_default = true;
                        if let Some(top) = scope_stack.last_mut() {
                            *top = next_scope_id;
                            next_scope_id = next_scope_id.wrapping_add(1);
                        }
                    }
                    _ => {
                        return Err(AirError::InvalidInput(
                            "AIRN unexpected SWITCH_DEFAULT".to_string(),
                        ))
                    }
                },
                AIRN_OP_SWITCH_END => {
                    if !matches!(cfg_stack.pop(), Some(CfgFrame::Switch { .. })) {
                        return Err(AirError::InvalidInput(
                            "AIRN unmatched SWITCH_END".to_string(),
                        ));
                    }
                    scope_stack.pop();
                }
                AIRN_OP_BREAK | AIRN_OP_CONTINUE => {
                    if !cfg_stack.iter().any(|f| matches!(f, CfgFrame::Loop)) {
                        return Err(AirError::InvalidInput(
                            "AIRN BREAK/CONTINUE outside loop".to_string(),
                        ));
                    }
                }
                AIRN_OP_RETURN => {
                    if extra.len() > 1 {
                        return Err(AirError::InvalidInput("AIRN bad RETURN".to_string()));
                    }
                    if let Some(&rv) = extra.first() {
                        check_ssa(rv, &defined)?;
                    }
                }
                AIRN_OP_FENCE | AIRN_OP_UNREACHABLE => {}
                _ => {
                    return Err(AirError::InvalidInput(format!(
                        "AIRN unknown opcode {opcode}"
                    )));
                }
            }

            if result_ssa != AIRN_NO_SSA {
                if result_ssa >= num_ssa_defs || defined[result_ssa as usize] {
                    return Err(AirError::InvalidInput(format!(
                        "AIRN invalid or duplicate SSA def %{result_ssa}"
                    )));
                }
                defined[result_ssa as usize] = true;
                ssa_scope[result_ssa as usize] = *scope_stack.last().unwrap_or(&0);
                ssa_type[result_ssa as usize] = type_id;
            }
            total_insts = total_insts.saturating_add(1);
        }

        if !cfg_stack.is_empty() {
            return Err(AirError::InvalidInput(
                "AIRN unclosed structured CFG block at function end".to_string(),
            ));
        }
    }

    if !has_entry {
        return Err(AirError::InvalidInput(
            "AIRN module has no entry function".to_string(),
        ));
    }
    if cur.remaining() != 0 {
        return Err(AirError::InvalidInput(format!(
            "AIRN trailing unconsumed bytes: {}",
            cur.remaining()
        )));
    }

    Ok(AirnSummary {
        entry_point,
        flags,
        stage,
        workgroup_size: [wg_x, wg_y, wg_z],
        local_size_spec_id_base: spec_id_base,
        binding_mask,
        readonly_mask,
        num_bindings,
        num_tg_slots,
        num_types,
        num_consts,
        num_globals,
        num_funcs,
        total_insts,
    })
}
