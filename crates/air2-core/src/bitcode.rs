// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust LLVM IR Bitcode decoder for Apple AIR (v1 and v2, typed and opaque pointers).

use std::collections::{BTreeMap, HashMap};

use crate::air_ir::{
    AirBasicBlock, AirConst, AirFunction, AirGlobal, AirInst, AirMd, AirModule, AirType, AirValue,
    AirValueKind, AtomicRmwOp, BinOp, BlockId, CastOp, CmpPred, MdId, TypeId, UnOp, ValueId,
};
use crate::bitstream::{BitRecordRef, BitstreamReader, StreamItemRef, BLOCKINFO_BLOCK_ID};
use crate::error::AirError;
use crate::metallib::unwrap_bitcode_slice;

// Block IDs from llvm/Bitcode/LLVMBitCodes.h
const MODULE_BLOCK_ID: u32 = 8;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const METADATA_BLOCK_ID: u32 = 15;
const TYPE_BLOCK_ID_NEW: u32 = 17;
const STRTAB_BLOCK_ID: u32 = 23;

// Module record codes
const MODULE_CODE_VERSION: u32 = 1;
const MODULE_CODE_TRIPLE: u32 = 2;
const MODULE_CODE_DATALAYOUT: u32 = 3;
const MODULE_CODE_SECTIONNAME: u32 = 5;
const MODULE_CODE_GLOBALVAR: u32 = 7;
const MODULE_CODE_FUNCTION: u32 = 8;

// Type record codes
const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_DOUBLE: u32 = 4;
const TYPE_CODE_LABEL: u32 = 5;
const TYPE_CODE_OPAQUE: u32 = 6;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_POINTER: u32 = 8;
const TYPE_CODE_FUNCTION_OLD: u32 = 9;
const TYPE_CODE_HALF: u32 = 10;
const TYPE_CODE_ARRAY: u32 = 11;
const TYPE_CODE_VECTOR: u32 = 12;
const TYPE_CODE_METADATA: u32 = 16;
const TYPE_CODE_STRUCT_ANON: u32 = 18;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;
const TYPE_CODE_BFLOAT: u32 = 23;
const TYPE_CODE_OPAQUE_POINTER: u32 = 25;

// Constants record codes
const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_NULL: u32 = 2;
const CST_CODE_UNDEF: u32 = 3;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_WIDE_INTEGER: u32 = 5;
const CST_CODE_FLOAT: u32 = 6;
const CST_CODE_AGGREGATE: u32 = 7;
const CST_CODE_STRING: u32 = 8;
const CST_CODE_CSTRING: u32 = 9;
const CST_CODE_CE_BINOP: u32 = 10;
const CST_CODE_CE_CAST: u32 = 11;
const CST_CODE_CE_GEP_OLD: u32 = 12;
const CST_CODE_CE_INBOUNDS_GEP: u32 = 20;
const CST_CODE_DATA: u32 = 22;
const CST_CODE_POISON: u32 = 26;
const CST_CODE_CE_GEP: u32 = 32;

// Metadata record codes
const METADATA_STRING_OLD: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_DISTINCT_NODE: u32 = 5;
const METADATA_NAMED_NODE: u32 = 10;
const METADATA_STRINGS: u32 = 35;

// Function record codes
const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_BINOP: u32 = 2;
const FUNC_CODE_INST_CAST: u32 = 3;
const FUNC_CODE_INST_GEP_OLD: u32 = 4;
const FUNC_CODE_INST_SELECT: u32 = 5;
const FUNC_CODE_INST_EXTRACTELT: u32 = 6;
const FUNC_CODE_INST_INSERTELT: u32 = 7;
const FUNC_CODE_INST_SHUFFLEVEC: u32 = 8;
const FUNC_CODE_INST_CMP: u32 = 9;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_BR: u32 = 11;
const FUNC_CODE_INST_SWITCH: u32 = 12;
const FUNC_CODE_INST_UNREACHABLE: u32 = 15;
const FUNC_CODE_INST_PHI: u32 = 16;
const FUNC_CODE_INST_ALLOCA: u32 = 19;
const FUNC_CODE_INST_LOAD: u32 = 20;
const FUNC_CODE_INST_STORE_OLD: u32 = 24;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_INSERTVAL: u32 = 27;
const FUNC_CODE_INST_CMP2: u32 = 28;
const FUNC_CODE_INST_VSELECT: u32 = 29;
const FUNC_CODE_INST_INBOUNDS_GEP_OLD: u32 = 30;
const FUNC_CODE_INST_CALL: u32 = 34;
const FUNC_CODE_INST_FENCE: u32 = 36;
const FUNC_CODE_INST_ATOMICRMW_OLD: u32 = 38;
const FUNC_CODE_INST_LOADATOMIC: u32 = 41;
const FUNC_CODE_INST_STOREATOMIC_OLD: u32 = 42;
const FUNC_CODE_INST_GEP: u32 = 43;
const FUNC_CODE_INST_STORE: u32 = 44;
const FUNC_CODE_INST_STOREATOMIC: u32 = 45;
const FUNC_CODE_INST_UNOP: u32 = 56;
const FUNC_CODE_INST_FREEZE: u32 = 58;
const FUNC_CODE_INST_ATOMICRMW: u32 = 59;

// Value symtab codes
const VST_CODE_ENTRY: u32 = 1;
const VST_CODE_FNENTRY: u32 = 3;

// Limits against adversarial bitcode inputs
const MAX_TYPES: usize = 32_768;
const MAX_VALUES: usize = 262_144;
const MAX_BLOCKS: usize = 4096;
const MAX_INSTS: usize = 65_536;
const MAX_METADATA: usize = 131_072;
const MAX_STRTAB_BYTES: usize = 16 * 1024 * 1024;
const MAX_FUNCTIONS: usize = 4096;
const MAX_GLOBALS: usize = 8192;

#[inline]
fn decode_sign_rotated(v: u64) -> i64 {
    if (v & 1) == 0 {
        (v >> 1) as i64
    } else if v != 1 {
        -((v >> 1) as i64)
    } else {
        i64::MIN
    }
}

fn ops_to_string(ops: &[u64]) -> String {
    let bytes: Vec<u8> = ops.iter().map(|&v| (v & 0xFF) as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

pub fn parse_bitcode(raw: &[u8]) -> Result<AirModule, AirError> {
    let bc = unwrap_bitcode_slice(raw)?;
    let mut reader = BitstreamReader::new(bc)?;
    let mut decoder = ModuleDecoder::new();

    loop {
        match reader.next_item_ref()? {
            StreamItemRef::SubBlock {
                id,
                code_len,
                end_bit,
            } => match id {
                MODULE_BLOCK_ID => {
                    reader.enter_subblock(id, code_len, end_bit)?;
                    decoder.parse_module_block(&mut reader)?;
                }
                STRTAB_BLOCK_ID => {
                    reader.enter_subblock(id, code_len, end_bit)?;
                    decoder.parse_strtab_block(&mut reader)?;
                }
                _ => {
                    reader.skip_subblock(end_bit)?;
                }
            },
            StreamItemRef::Record(_) => {}
            StreamItemRef::EndBlock => break,
        }
    }

    decoder.finish()
}

const MAX_SECTIONS: usize = 256;
const MAX_NAMED_METADATA: usize = 256;
const MAX_V1_VALUE_NAMES: usize = 16_384;
const MAX_STRUCT_FIELDS: usize = 256;
const MAX_FUNC_PARAMS: usize = 256;
const MAX_VECTOR_LEN: u32 = 64;
const MAX_ARRAY_LEN: u64 = 65_536;
const MAX_CONST_DATA_ELEMS_TOTAL: usize = 262_144;
const MAX_TOTAL_LOCAL_VALUES: usize = 262_144;

struct ModuleDecoder {
    version: u32,
    types: Vec<AirType>,
    globals: Vec<AirGlobal>,
    functions: Vec<AirFunction>,
    module_values: Vec<AirValue>,
    metadata: Vec<AirMd>,
    named_metadata: BTreeMap<String, Vec<MdId>>,
    sections: Vec<String>,
    strtab: Vec<u8>,
    target_triple: String,
    data_layout: String,
    next_func_body: usize,
    v1_value_names: BTreeMap<ValueId, String>,
    seen_function_body: bool,
    total_const_data_elems: usize,
    total_local_values: usize,
    i1_type_cache: Option<TypeId>,
    ptr_type_cache: HashMap<(Option<TypeId>, u32), TypeId>,
}

impl ModuleDecoder {
    fn new() -> Self {
        Self {
            version: 1,
            types: Vec::with_capacity(64),
            globals: Vec::new(),
            functions: Vec::with_capacity(32),
            module_values: Vec::with_capacity(128),
            metadata: Vec::with_capacity(128),
            named_metadata: BTreeMap::new(),
            sections: Vec::new(),
            strtab: Vec::new(),
            target_triple: String::new(),
            data_layout: String::new(),
            next_func_body: 0,
            v1_value_names: BTreeMap::new(),
            seen_function_body: false,
            total_const_data_elems: 0,
            total_local_values: 0,
            i1_type_cache: None,
            ptr_type_cache: HashMap::new(),
        }
    }

    fn push_module_value(&mut self, val: AirValue) -> Result<ValueId, AirError> {
        if self.seen_function_body {
            return Err(AirError::Bitcode(
                "module-level value definition after FUNCTION_BLOCK is unsupported".to_string(),
            ));
        }
        if self.module_values.len() >= MAX_VALUES {
            return Err(AirError::Bitcode("module value table limit exceeded".to_string()));
        }
        let id = self.module_values.len();
        self.module_values.push(val);
        Ok(id)
    }

    fn get_or_add_ptr_type(
        &mut self,
        pointee: Option<TypeId>,
        addr_space: u32,
    ) -> Result<TypeId, AirError> {
        if let Some(&pos) = self.ptr_type_cache.get(&(pointee, addr_space)) {
            return Ok(pos);
        }
        if let Some(pos) = self.types.iter().position(|t| {
            matches!(
                t,
                AirType::Pointer {
                    pointee: p,
                    addr_space: a
                } if *p == pointee && *a == addr_space
            )
        }) {
            self.ptr_type_cache.insert((pointee, addr_space), pos);
            return Ok(pos);
        }
        if self.types.len() >= MAX_TYPES {
            return Err(AirError::Bitcode("type table exceeds limit".to_string()));
        }
        let id = self.types.len();
        self.types.push(AirType::Pointer {
            pointee,
            addr_space,
        });
        self.ptr_type_cache.insert((pointee, addr_space), id);
        Ok(id)
    }

    fn get_or_add_i1_type(&mut self) -> Result<TypeId, AirError> {
        if let Some(pos) = self.i1_type_cache {
            return Ok(pos);
        }
        if let Some(pos) = self
            .types
            .iter()
            .position(|t| matches!(t, AirType::Int(1)))
        {
            self.i1_type_cache = Some(pos);
            return Ok(pos);
        }
        if self.types.len() >= MAX_TYPES {
            return Err(AirError::Bitcode("type table exceeds limit".to_string()));
        }
        let id = self.types.len();
        self.types.push(AirType::Int(1));
        self.i1_type_cache = Some(id);
        Ok(id)
    }

    fn get_or_add_vec_i1_type(&mut self, len: u32) -> Result<TypeId, AirError> {
        let i1 = self.get_or_add_i1_type()?;
        if let Some(pos) = self
            .types
            .iter()
            .position(|t| matches!(t, AirType::Vector { elem, len: l } if *elem == i1 && *l == len))
        {
            return Ok(pos);
        }
        if self.types.len() >= MAX_TYPES {
            return Err(AirError::Bitcode("type table exceeds limit".to_string()));
        }
        let id = self.types.len();
        self.types.push(AirType::Vector { elem: i1, len });
        Ok(id)
    }

    /// Verify all types are acyclic (non-pointer nesting depth <= 24) to prevent stack overflow.
    fn validate_types_acyclic(&self) -> Result<(), AirError> {
        // 0 = unvisited, 1 = visiting, 2 = verified
        let mut state = vec![0u8; self.types.len()];
        for start in 0..self.types.len() {
            if state[start] != 0 {
                continue;
            }
            let mut stack: Vec<(TypeId, usize, u32)> = vec![(start, 0, 0)];
            state[start] = 1;
            while let Some((tid, child_idx, depth)) = stack.last_mut() {
                let cur_id = *tid;
                let cur_depth = *depth;
                if cur_depth > 24 {
                    return Err(AirError::Bitcode("type nesting depth exceeds 24".to_string()));
                }
                let next_child = match &self.types[cur_id] {
                    AirType::Array { elem, .. } | AirType::Vector { elem, .. } => {
                        if *child_idx == 0 {
                            *child_idx = 1;
                            Some(*elem)
                        } else {
                            None
                        }
                    }
                    AirType::Struct { fields, .. } => {
                        if *child_idx < fields.len() {
                            let c = fields[*child_idx];
                            *child_idx += 1;
                            Some(c)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(c) = next_child {
                    if c >= self.types.len() {
                        return Err(AirError::Bitcode("nested type ID out of range".to_string()));
                    }
                    if state[c] == 1 {
                        return Err(AirError::Bitcode("cyclic AIR type definition".to_string()));
                    }
                    if state[c] == 0 {
                        state[c] = 1;
                        stack.push((c, 0, cur_depth + 1));
                    }
                } else {
                    state[cur_id] = 2;
                    stack.pop();
                }
            }
        }
        Ok(())
    }

    fn parse_strtab_block(&mut self, reader: &mut BitstreamReader<'_>) -> Result<(), AirError> {
        loop {
            match reader.next_item_ref()? {
                StreamItemRef::Record(rec) => {
                    if let Some(blob) = rec.blob {
                        if self.strtab.len().saturating_add(blob.len()) > MAX_STRTAB_BYTES {
                            return Err(AirError::Bitcode("strtab size cap exceeded".to_string()));
                        }
                        self.strtab.extend_from_slice(blob);
                    }
                }
                StreamItemRef::SubBlock { end_bit, .. } => reader.skip_subblock(end_bit)?,
                StreamItemRef::EndBlock => return Ok(()),
            }
        }
    }

    fn parse_module_block(&mut self, reader: &mut BitstreamReader<'_>) -> Result<(), AirError> {
        loop {
            match reader.next_item_ref()? {
                StreamItemRef::SubBlock {
                    id,
                    code_len,
                    end_bit,
                } => match id {
                    BLOCKINFO_BLOCK_ID => reader.read_blockinfo(code_len, end_bit)?,
                    TYPE_BLOCK_ID_NEW => {
                        reader.enter_subblock(id, code_len, end_bit)?;
                        self.parse_type_block(reader)?;
                    }
                    CONSTANTS_BLOCK_ID => {
                        reader.enter_subblock(id, code_len, end_bit)?;
                        let mut consts = Vec::new();
                        self.parse_constants_block(reader, &mut consts)?;
                        for c in consts {
                            self.push_module_value(c)?;
                        }
                    }
                    METADATA_BLOCK_ID => {
                        reader.enter_subblock(id, code_len, end_bit)?;
                        self.parse_metadata_block(reader)?;
                    }
                    FUNCTION_BLOCK_ID => {
                        self.seen_function_body = true;
                        reader.enter_subblock(id, code_len, end_bit)?;
                        self.parse_function_block(reader)?;
                    }
                    VALUE_SYMTAB_BLOCK_ID => {
                        reader.enter_subblock(id, code_len, end_bit)?;
                        self.parse_module_vst(reader)?;
                    }
                    _ => reader.skip_subblock(end_bit)?,
                },
                StreamItemRef::Record(rec) => self.handle_module_record(rec)?,
                StreamItemRef::EndBlock => return Ok(()),
            }
        }
    }

    fn handle_module_record(&mut self, rec: BitRecordRef<'_, '_>) -> Result<(), AirError> {
        match rec.code {
            MODULE_CODE_VERSION => {
                if let Some(&v) = rec.ops.first() {
                    self.version = v as u32;
                }
            }
            MODULE_CODE_TRIPLE => {
                self.target_triple = ops_to_string(rec.ops);
            }
            MODULE_CODE_DATALAYOUT => {
                self.data_layout = ops_to_string(rec.ops);
            }
            MODULE_CODE_SECTIONNAME => {
                if self.sections.len() >= MAX_SECTIONS {
                    return Err(AirError::Bitcode("section name table limit exceeded".to_string()));
                }
                self.sections.push(ops_to_string(rec.ops));
            }
            MODULE_CODE_GLOBALVAR => {
                if self.globals.len() >= MAX_GLOBALS {
                    return Err(AirError::Bitcode("global variable limit exceeded".to_string()));
                }
                let (strtab_range, off) = if self.version >= 2 {
                    if rec.ops.len() < 4 {
                        return Err(AirError::Bitcode("truncated GLOBALVAR v2 record".to_string()));
                    }
                    let soff = usize::try_from(rec.ops[0])
                        .map_err(|_| AirError::Bitcode("GLOBALVAR strtab offset overflow".to_string()))?;
                    let slen = usize::try_from(rec.ops[1])
                        .map_err(|_| AirError::Bitcode("GLOBALVAR strtab len overflow".to_string()))?;
                    (Some((soff, slen)), 2usize)
                } else {
                    if rec.ops.len() < 2 {
                        return Err(AirError::Bitcode("truncated GLOBALVAR record".to_string()));
                    }
                    (None, 0usize)
                };
                let raw_ty = usize::try_from(rec.ops[off])
                    .map_err(|_| AirError::Bitcode("GLOBALVAR type id overflow".to_string()))?;
                let flags = rec.ops[off + 1];
                let is_const = (flags & 1) != 0;
                let explicit_type = (flags & 2) != 0;
                let addr_space = (flags >> 2) as u32;
                let init_raw = rec.ops.get(off + 2).copied().unwrap_or(0);
                let sec_raw = usize::try_from(rec.ops.get(off + 5).copied().unwrap_or(0))
                    .unwrap_or(usize::MAX);
                let section = if sec_raw > 0 {
                    self.sections.get(sec_raw - 1).cloned().unwrap_or_default()
                } else {
                    String::new()
                };

                let (value_ty, ptr_ty, eff_as) = if explicit_type {
                    if raw_ty >= self.types.len() {
                        return Err(AirError::Bitcode("GLOBALVAR type out of range".to_string()));
                    }
                    let pty = self.get_or_add_ptr_type(Some(raw_ty), addr_space)?;
                    (raw_ty, pty, addr_space)
                } else {
                    let (vty, pas) = match self.types.get(raw_ty) {
                        Some(AirType::Pointer {
                            pointee: Some(p),
                            addr_space: a,
                        }) => (*p, *a),
                        Some(_) => (raw_ty, addr_space),
                        None => {
                            return Err(AirError::Bitcode(
                                "GLOBALVAR pointer type out of range".to_string(),
                            ));
                        }
                    };
                    (vty, raw_ty, pas)
                };

                let gidx = self.globals.len();
                let val_id = self.push_module_value(AirValue {
                    ty: ptr_ty,
                    kind: AirValueKind::Global(gidx),
                })?;
                let init_val = if init_raw > 0 {
                    Some(
                        usize::try_from(init_raw - 1)
                            .map_err(|_| AirError::Bitcode("GLOBALVAR init id overflow".to_string()))?,
                    )
                } else {
                    None
                };
                self.globals.push(AirGlobal {
                    name: String::new(),
                    value_id: val_id,
                    value_ty,
                    ptr_ty,
                    addr_space: eff_as,
                    is_const,
                    section,
                    init_val,
                    strtab_range,
                });
            }
            MODULE_CODE_FUNCTION => {
                if self.functions.len() >= MAX_FUNCTIONS {
                    return Err(AirError::Bitcode("function count limit exceeded".to_string()));
                }
                let (strtab_range, off) = if self.version >= 2 {
                    if rec.ops.len() < 5 {
                        return Err(AirError::Bitcode("truncated FUNCTION v2 record".to_string()));
                    }
                    let soff = usize::try_from(rec.ops[0])
                        .map_err(|_| AirError::Bitcode("FUNCTION strtab offset overflow".to_string()))?;
                    let slen = usize::try_from(rec.ops[1])
                        .map_err(|_| AirError::Bitcode("FUNCTION strtab len overflow".to_string()))?;
                    (Some((soff, slen)), 2usize)
                } else {
                    if rec.ops.len() < 3 {
                        return Err(AirError::Bitcode("truncated FUNCTION record".to_string()));
                    }
                    (None, 0usize)
                };
                let raw_ty = usize::try_from(rec.ops[off])
                    .map_err(|_| AirError::Bitcode("FUNCTION type id overflow".to_string()))?;
                let is_proto = rec.ops.get(off + 2).copied().unwrap_or(0) != 0;
                let sec_raw = usize::try_from(rec.ops.get(off + 6).copied().unwrap_or(0))
                    .unwrap_or(usize::MAX);
                let section = if sec_raw > 0 {
                    self.sections.get(sec_raw - 1).cloned().unwrap_or_default()
                } else {
                    String::new()
                };

                let func_ty = match self.types.get(raw_ty) {
                    Some(AirType::Function { .. }) => raw_ty,
                    Some(AirType::Pointer {
                        pointee: Some(p), ..
                    }) => *p,
                    _ => {
                        return Err(AirError::Bitcode(
                            "FUNCTION record references non-function type".to_string(),
                        ));
                    }
                };
                let (ret_ty, param_tys) = match self.types.get(func_ty) {
                    Some(AirType::Function { ret, params, .. }) => (*ret, params.clone()),
                    _ => {
                        return Err(AirError::Bitcode(
                            "FUNCTION resolved type is not Function".to_string(),
                        ));
                    }
                };
                let ptr_ty = self.get_or_add_ptr_type(Some(func_ty), 0)?;
                let fidx = self.functions.len();
                let val_id = self.push_module_value(AirValue {
                    ty: ptr_ty,
                    kind: AirValueKind::Function(fidx),
                })?;
                self.functions.push(AirFunction {
                    name: String::new(),
                    value_id: val_id,
                    func_ty,
                    ret_ty,
                    param_tys,
                    is_proto,
                    section,
                    blocks: Vec::new(),
                    local_values: Vec::new(),
                    arg_value_base: 0,
                    strtab_range,
                });
            }
            _ => {}
        }
        Ok(())
    }

    fn parse_type_block(&mut self, reader: &mut BitstreamReader<'_>) -> Result<(), AirError> {
        let mut pending_struct_name: Option<String> = None;
        loop {
            match reader.next_item_ref()? {
                StreamItemRef::Record(rec) => {
                    if rec.code == TYPE_CODE_NUMENTRY {
                        let n = rec.ops.first().copied().unwrap_or(0) as usize;
                        if n > MAX_TYPES {
                            return Err(AirError::Bitcode("type table exceeds limit".to_string()));
                        }
                        self.types.reserve(n);
                        continue;
                    }
                    if rec.code == TYPE_CODE_STRUCT_NAME {
                        pending_struct_name = Some(ops_to_string(rec.ops));
                        continue;
                    }
                    if self.types.len() >= MAX_TYPES {
                        return Err(AirError::Bitcode("type table exceeds limit".to_string()));
                    }
                    let ty = match rec.code {
                        TYPE_CODE_VOID => AirType::Void,
                        TYPE_CODE_HALF => AirType::Half,
                        TYPE_CODE_BFLOAT => AirType::BFloat,
                        TYPE_CODE_FLOAT => AirType::Float,
                        TYPE_CODE_DOUBLE => AirType::Double,
                        TYPE_CODE_LABEL => AirType::Label,
                        TYPE_CODE_OPAQUE => AirType::Opaque,
                        TYPE_CODE_METADATA => AirType::Metadata,
                        TYPE_CODE_INTEGER => {
                            let w = rec.ops.first().copied().unwrap_or(0) as u32;
                            if w == 0 || w > 128 {
                                return Err(AirError::Bitcode(format!(
                                    "unsupported integer bit width {w}"
                                )));
                            }
                            AirType::Int(w)
                        }
                        TYPE_CODE_POINTER => {
                            let pointee = rec.ops.first().copied().ok_or_else(|| {
                                AirError::Bitcode("POINTER missing pointee".to_string())
                            })? as usize;
                            let addr_space = rec.ops.get(1).copied().unwrap_or(0) as u32;
                            AirType::Pointer {
                                pointee: Some(pointee),
                                addr_space,
                            }
                        }
                        TYPE_CODE_OPAQUE_POINTER => {
                            let addr_space = rec.ops.first().copied().unwrap_or(0) as u32;
                            AirType::Pointer {
                                pointee: None,
                                addr_space,
                            }
                        }
                        TYPE_CODE_ARRAY => {
                            if rec.ops.len() < 2 {
                                return Err(AirError::Bitcode("ARRAY missing operands".to_string()));
                            }
                            let len = rec.ops[0];
                            if len > MAX_ARRAY_LEN {
                                return Err(AirError::Bitcode(format!(
                                    "ARRAY length {len} exceeds cap {MAX_ARRAY_LEN}"
                                )));
                            }
                            let elem = usize::try_from(rec.ops[1])
                                .map_err(|_| AirError::Bitcode("ARRAY elem type overflow".to_string()))?;
                            AirType::Array { len, elem }
                        }
                        TYPE_CODE_VECTOR => {
                            if rec.ops.len() < 2 {
                                return Err(AirError::Bitcode("VECTOR missing operands".to_string()));
                            }
                            let len = u32::try_from(rec.ops[0])
                                .map_err(|_| AirError::Bitcode("VECTOR len overflow".to_string()))?;
                            if len == 0 || len > MAX_VECTOR_LEN {
                                return Err(AirError::Bitcode(format!(
                                    "VECTOR length {len} out of range (1..={MAX_VECTOR_LEN})"
                                )));
                            }
                            let elem = usize::try_from(rec.ops[1])
                                .map_err(|_| AirError::Bitcode("VECTOR elem type overflow".to_string()))?;
                            AirType::Vector { len, elem }
                        }
                        TYPE_CODE_STRUCT_ANON => {
                            if rec.ops.is_empty() {
                                return Err(AirError::Bitcode("STRUCT_ANON empty".to_string()));
                            }
                            if rec.ops.len() - 1 > MAX_STRUCT_FIELDS {
                                return Err(AirError::Bitcode(
                                    "STRUCT_ANON field count exceeds limit".to_string(),
                                ));
                            }
                            let packed = rec.ops[0] != 0;
                            let fields: Result<Vec<usize>, _> = rec.ops[1..]
                                .iter()
                                .map(|&v| {
                                    usize::try_from(v).map_err(|_| {
                                        AirError::Bitcode("STRUCT field type overflow".to_string())
                                    })
                                })
                                .collect();
                            AirType::Struct {
                                name: None,
                                packed,
                                fields: fields?,
                            }
                        }
                        TYPE_CODE_STRUCT_NAMED => {
                            if rec.ops.is_empty() {
                                return Err(AirError::Bitcode("STRUCT_NAMED empty".to_string()));
                            }
                            if rec.ops.len() - 1 > MAX_STRUCT_FIELDS {
                                return Err(AirError::Bitcode(
                                    "STRUCT_NAMED field count exceeds limit".to_string(),
                                ));
                            }
                            let packed = rec.ops[0] != 0;
                            let fields: Result<Vec<usize>, _> = rec.ops[1..]
                                .iter()
                                .map(|&v| {
                                    usize::try_from(v).map_err(|_| {
                                        AirError::Bitcode("STRUCT field type overflow".to_string())
                                    })
                                })
                                .collect();
                            AirType::Struct {
                                name: pending_struct_name.take(),
                                packed,
                                fields: fields?,
                            }
                        }
                        TYPE_CODE_FUNCTION => {
                            if rec.ops.len() < 2 {
                                return Err(AirError::Bitcode("FUNCTION type truncated".to_string()));
                            }
                            if rec.ops.len() - 2 > MAX_FUNC_PARAMS {
                                return Err(AirError::Bitcode(
                                    "FUNCTION parameter count exceeds limit".to_string(),
                                ));
                            }
                            let vararg = rec.ops[0] != 0;
                            let ret = usize::try_from(rec.ops[1])
                                .map_err(|_| AirError::Bitcode("FUNCTION ret type overflow".to_string()))?;
                            let params: Result<Vec<usize>, _> = rec.ops[2..]
                                .iter()
                                .map(|&v| {
                                    usize::try_from(v).map_err(|_| {
                                        AirError::Bitcode("FUNCTION param type overflow".to_string())
                                    })
                                })
                                .collect();
                            AirType::Function {
                                ret,
                                params: params?,
                                vararg,
                            }
                        }
                        TYPE_CODE_FUNCTION_OLD => {
                            if rec.ops.len() < 3 {
                                return Err(AirError::Bitcode(
                                    "FUNCTION_OLD type truncated".to_string(),
                                ));
                            }
                            if rec.ops.len() - 3 > MAX_FUNC_PARAMS {
                                return Err(AirError::Bitcode(
                                    "FUNCTION_OLD parameter count exceeds limit".to_string(),
                                ));
                            }
                            let vararg = rec.ops[0] != 0;
                            let ret = usize::try_from(rec.ops[2])
                                .map_err(|_| AirError::Bitcode("FUNCTION_OLD ret type overflow".to_string()))?;
                            let params: Result<Vec<usize>, _> = rec.ops[3..]
                                .iter()
                                .map(|&v| {
                                    usize::try_from(v).map_err(|_| {
                                        AirError::Bitcode("FUNCTION_OLD param type overflow".to_string())
                                    })
                                })
                                .collect();
                            AirType::Function {
                                ret,
                                params: params?,
                                vararg,
                            }
                        }
                        _ => AirType::Opaque,
                    };
                    self.types.push(ty);
                }
                StreamItemRef::SubBlock { end_bit, .. } => reader.skip_subblock(end_bit)?,
                StreamItemRef::EndBlock => {
                    self.validate_types_acyclic()?;
                    return Ok(());
                }
            }
        }
    }

    fn parse_constants_block(
        &mut self,
        reader: &mut BitstreamReader<'_>,
        out: &mut Vec<AirValue>,
    ) -> Result<(), AirError> {
        let mut cur_ty: Option<TypeId> = None;
        loop {
            match reader.next_item_ref()? {
                StreamItemRef::Record(rec) => {
                    if rec.code == CST_CODE_SETTYPE {
                        let t = usize::try_from(rec.ops.first().copied().ok_or_else(|| {
                            AirError::Bitcode("SETTYPE missing type id".to_string())
                        })?)
                        .map_err(|_| AirError::Bitcode("SETTYPE type id overflow".to_string()))?;
                        if t >= self.types.len() {
                            return Err(AirError::Bitcode(
                                "CONSTANTS SETTYPE out of bounds".to_string(),
                            ));
                        }
                        cur_ty = Some(t);
                        continue;
                    }
                    let ty = cur_ty.ok_or_else(|| {
                        AirError::Bitcode("constant record before CST_CODE_SETTYPE".to_string())
                    })?;
                    if out.len() >= MAX_VALUES {
                        return Err(AirError::Bitcode("constants table limit exceeded".to_string()));
                    }
                    let c = match rec.code {
                        CST_CODE_NULL => AirConst::Null,
                        CST_CODE_UNDEF => AirConst::Undef,
                        CST_CODE_POISON => AirConst::Poison,
                        CST_CODE_INTEGER => {
                            let raw = rec.ops.first().copied().unwrap_or(0);
                            let signed = decode_sign_rotated(raw);
                            AirConst::Int(signed as u64)
                        }
                        CST_CODE_WIDE_INTEGER => {
                            let raw = rec.ops.first().copied().unwrap_or(0);
                            let signed = decode_sign_rotated(raw);
                            AirConst::Int(signed as u64)
                        }
                        CST_CODE_FLOAT => {
                            let bits = rec.ops.first().copied().unwrap_or(0);
                            let scalar_ty = match self.types.get(ty) {
                                Some(AirType::Vector { elem, .. }) => self.types.get(*elem),
                                other => other,
                            };
                            match scalar_ty {
                                Some(AirType::Half) => AirConst::Float16(bits as u16),
                                Some(AirType::BFloat) => AirConst::BFloat16(bits as u16),
                                Some(AirType::Float) => AirConst::Float32(f32::from_bits(bits as u32)),
                                Some(AirType::Double) => AirConst::Float64(f64::from_bits(bits)),
                                _ => AirConst::Float32(f32::from_bits(bits as u32)),
                            }
                        }
                        CST_CODE_AGGREGATE => {
                            self.total_const_data_elems = self
                                .total_const_data_elems
                                .saturating_add(rec.ops.len());
                            if self.total_const_data_elems > MAX_CONST_DATA_ELEMS_TOTAL {
                                return Err(AirError::Bitcode(
                                    "cumulative constant aggregate/data element cap exceeded"
                                        .to_string(),
                                ));
                            }
                            let elems: Result<Vec<ValueId>, _> = rec
                                .ops
                                .iter()
                                .map(|&v| {
                                    usize::try_from(v).map_err(|_| {
                                        AirError::Bitcode("AGGREGATE value id overflow".to_string())
                                    })
                                })
                                .collect();
                            AirConst::Aggregate(elems?)
                        }
                        CST_CODE_DATA | CST_CODE_STRING => {
                            self.total_const_data_elems = self
                                .total_const_data_elems
                                .saturating_add(rec.ops.len());
                            if self.total_const_data_elems > MAX_CONST_DATA_ELEMS_TOTAL {
                                return Err(AirError::Bitcode(
                                    "cumulative constant data element cap exceeded".to_string(),
                                ));
                            }
                            AirConst::Data(rec.ops.to_vec())
                        }
                        CST_CODE_CSTRING => {
                            self.total_const_data_elems = self
                                .total_const_data_elems
                                .saturating_add(rec.ops.len() + 1);
                            if self.total_const_data_elems > MAX_CONST_DATA_ELEMS_TOTAL {
                                return Err(AirError::Bitcode(
                                    "cumulative constant data element cap exceeded".to_string(),
                                ));
                            }
                            let mut d = Vec::with_capacity(rec.ops.len() + 1);
                            d.extend_from_slice(rec.ops);
                            d.push(0);
                            AirConst::Data(d)
                        }
                        CST_CODE_CE_CAST => {
                            if rec.ops.len() < 3 {
                                return Err(AirError::Bitcode("CE_CAST truncated".to_string()));
                            }
                            let op = decode_cast_op(rec.ops[0])?;
                            let val = usize::try_from(rec.ops[2])
                                .map_err(|_| AirError::Bitcode("CE_CAST value id overflow".to_string()))?;
                            AirConst::ConstCast { op, val }
                        }
                        CST_CODE_CE_BINOP => {
                            if rec.ops.len() < 3 {
                                return Err(AirError::Bitcode("CE_BINOP truncated".to_string()));
                            }
                            let is_fp = self.is_fp_type(ty, 0);
                            let op = decode_bin_op(rec.ops[0], is_fp)?;
                            let lhs = usize::try_from(rec.ops[1])
                                .map_err(|_| AirError::Bitcode("CE_BINOP lhs overflow".to_string()))?;
                            let rhs = usize::try_from(rec.ops[2])
                                .map_err(|_| AirError::Bitcode("CE_BINOP rhs overflow".to_string()))?;
                            AirConst::ConstBinOp { op, lhs, rhs }
                        }
                        CST_CODE_CE_GEP_OLD | CST_CODE_CE_INBOUNDS_GEP => {
                            // [opty?, base_ty, base_val, idx0_ty, idx0_val, ...]
                            let mut i = 0usize;
                            let mut src_elem_ty = None;
                            if rec.ops.len() % 2 == 1 {
                                src_elem_ty = Some(
                                    usize::try_from(rec.ops[0]).map_err(|_| {
                                        AirError::Bitcode("CE_GEP type overflow".to_string())
                                    })?,
                                );
                                i = 1;
                            }
                            if i + 2 > rec.ops.len() {
                                return Err(AirError::Bitcode("CE_GEP truncated".to_string()));
                            }
                            let base = usize::try_from(rec.ops[i + 1])
                                .map_err(|_| AirError::Bitcode("CE_GEP base overflow".to_string()))?;
                            i += 2;
                            let mut indices = Vec::new();
                            while i + 2 <= rec.ops.len() {
                                indices.push(
                                    usize::try_from(rec.ops[i + 1]).map_err(|_| {
                                        AirError::Bitcode("CE_GEP index overflow".to_string())
                                    })?,
                                );
                                i += 2;
                            }
                            AirConst::ConstGep {
                                source_elem_ty: src_elem_ty,
                                base,
                                indices,
                            }
                        }
                        CST_CODE_CE_GEP => {
                            // [elem_ty, flags, base_ty, base_val, idx0_ty, idx0_val, ...]
                            if rec.ops.len() < 4 {
                                return Err(AirError::Bitcode("CE_GEP v2 truncated".to_string()));
                            }
                            let src_elem_ty = Some(
                                usize::try_from(rec.ops[0])
                                    .map_err(|_| AirError::Bitcode("CE_GEP type overflow".to_string()))?,
                            );
                            let base = usize::try_from(rec.ops[3])
                                .map_err(|_| AirError::Bitcode("CE_GEP base overflow".to_string()))?;
                            let mut indices = Vec::new();
                            let mut i = 4;
                            while i + 2 <= rec.ops.len() {
                                indices.push(
                                    usize::try_from(rec.ops[i + 1]).map_err(|_| {
                                        AirError::Bitcode("CE_GEP index overflow".to_string())
                                    })?,
                                );
                                i += 2;
                            }
                            AirConst::ConstGep {
                                source_elem_ty: src_elem_ty,
                                base,
                                indices,
                            }
                        }
                        _ => AirConst::Undef,
                    };
                    out.push(AirValue {
                        ty,
                        kind: AirValueKind::Const(c),
                    });
                }
                StreamItemRef::SubBlock { end_bit, .. } => reader.skip_subblock(end_bit)?,
                StreamItemRef::EndBlock => return Ok(()),
            }
        }
    }

    fn parse_metadata_block(&mut self, reader: &mut BitstreamReader<'_>) -> Result<(), AirError> {
        let mut pending_name: Option<String> = None;
        loop {
            match reader.next_item_ref()? {
                StreamItemRef::Record(rec) => match rec.code {
                    METADATA_STRINGS => {
                        let count = rec.ops.first().copied().unwrap_or(0) as usize;
                        let blob_off = rec.ops.get(1).copied().unwrap_or(0) as usize;
                        let blob = rec.blob.ok_or_else(|| {
                            AirError::Bitcode("METADATA_STRINGS missing blob".to_string())
                        })?;
                        if blob_off > blob.len()
                            || self.metadata.len().saturating_add(count) > MAX_METADATA
                        {
                            return Err(AirError::Bitcode(
                                "METADATA_STRINGS bounds or cap exceeded".to_string(),
                            ));
                        }
                        let mut len_bit_pos = 0usize;
                        let len_bit_limit = blob_off.saturating_mul(8);
                        let mut str_pos = blob_off;
                        for _ in 0..count {
                            let slen =
                                read_blob_vbr6(blob, &mut len_bit_pos, len_bit_limit)? as usize;
                            let send = str_pos.checked_add(slen).ok_or_else(|| {
                                AirError::Bitcode("METADATA_STRINGS length overflow".to_string())
                            })?;
                            if send > blob.len() {
                                return Err(AirError::Bitcode(
                                    "METADATA_STRINGS string out of bounds".to_string(),
                                ));
                            }
                            let s = String::from_utf8_lossy(&blob[str_pos..send]).into_owned();
                            self.metadata.push(AirMd::String(s));
                            str_pos = send;
                        }
                    }
                    METADATA_STRING_OLD => {
                        if self.metadata.len() >= MAX_METADATA {
                            return Err(AirError::Bitcode("metadata cap exceeded".to_string()));
                        }
                        self.metadata.push(AirMd::String(ops_to_string(rec.ops)));
                    }
                    METADATA_VALUE => {
                        if self.metadata.len() >= MAX_METADATA || rec.ops.len() < 2 {
                            return Err(AirError::Bitcode("METADATA_VALUE invalid".to_string()));
                        }
                        self.metadata.push(AirMd::Value {
                            ty: rec.ops[0] as TypeId,
                            val: rec.ops[1] as ValueId,
                        });
                    }
                    METADATA_NODE | METADATA_DISTINCT_NODE => {
                        if self.metadata.len() >= MAX_METADATA {
                            return Err(AirError::Bitcode("metadata cap exceeded".to_string()));
                        }
                        let ops = rec
                            .ops
                            .iter()
                            .map(|&v| if v == 0 { None } else { Some((v - 1) as MdId) })
                            .collect();
                        self.metadata.push(AirMd::Node(ops));
                    }
                    METADATA_NAME => {
                        pending_name = Some(ops_to_string(rec.ops));
                    }
                    METADATA_NAMED_NODE => {
                        if let Some(name) = pending_name.take() {
                            if !self.named_metadata.contains_key(&name)
                                && self.named_metadata.len() >= MAX_NAMED_METADATA
                            {
                                return Err(AirError::Bitcode(
                                    "named metadata table limit exceeded".to_string(),
                                ));
                            }
                            let ids = rec.ops.iter().map(|&v| v as MdId).collect();
                            self.named_metadata.insert(name, ids);
                        }
                    }
                    // Skip debug metadata records that occupy metadata table IDs (code 37 = METADATA_INDEX does NOT).
                    12..=34 | 40..=49 => {
                        if self.metadata.len() >= MAX_METADATA {
                            return Err(AirError::Bitcode("metadata cap exceeded".to_string()));
                        }
                        self.metadata.push(AirMd::Null);
                    }
                    _ => {}
                },
                StreamItemRef::SubBlock { end_bit, .. } => reader.skip_subblock(end_bit)?,
                StreamItemRef::EndBlock => return Ok(()),
            }
        }
    }

    fn parse_module_vst(&mut self, reader: &mut BitstreamReader<'_>) -> Result<(), AirError> {
        loop {
            match reader.next_item_ref()? {
                StreamItemRef::Record(rec) => match rec.code {
                    VST_CODE_ENTRY
                        if rec.ops.len() >= 2 && self.v1_value_names.len() < MAX_V1_VALUE_NAMES =>
                    {
                        let vid = rec.ops[0] as ValueId;
                        let name = ops_to_string(&rec.ops[1..]);
                        self.v1_value_names.insert(vid, name);
                    }
                    VST_CODE_FNENTRY
                        if rec.ops.len() >= 3 && self.v1_value_names.len() < MAX_V1_VALUE_NAMES =>
                    {
                        let vid = rec.ops[0] as ValueId;
                        let name = ops_to_string(&rec.ops[2..]);
                        if !name.is_empty() {
                            self.v1_value_names.insert(vid, name);
                        }
                    }
                    _ => {}
                },
                StreamItemRef::SubBlock { end_bit, .. } => reader.skip_subblock(end_bit)?,
                StreamItemRef::EndBlock => return Ok(()),
            }
        }
    }

    fn is_fp_type(&self, ty: TypeId, depth: u32) -> bool {
        if depth > 24 {
            return false;
        }
        match self.types.get(ty) {
            Some(AirType::Half | AirType::Float | AirType::Double | AirType::BFloat) => true,
            Some(AirType::Vector { elem, .. }) => self.is_fp_type(*elem, depth + 1),
            _ => false,
        }
    }

    fn parse_function_block(&mut self, reader: &mut BitstreamReader<'_>) -> Result<(), AirError> {
        while self.next_func_body < self.functions.len() && self.functions[self.next_func_body].is_proto {
            self.next_func_body += 1;
        }
        if self.next_func_body >= self.functions.len() {
            return Err(AirError::Bitcode(
                "FUNCTION_BLOCK without matching function definition".to_string(),
            ));
        }
        let fn_idx = self.next_func_body;
        self.next_func_body += 1;

        let param_tys = self.functions[fn_idx].param_tys.clone();
        let mod_val_count = self.module_values.len();
        let mut local_values: Vec<AirValue> = Vec::with_capacity(param_tys.len() + 64);
        for (i, &pty) in param_tys.iter().enumerate() {
            local_values.push(AirValue {
                ty: pty,
                kind: AirValueKind::Arg(i),
            });
        }

        let mut blocks: Vec<AirBasicBlock> = Vec::new();
        let mut cur_bb: usize = 0;
        let mut inst_count: usize = 0;
        let mut next_val_id: usize = mod_val_count + local_values.len();

        let total_local_budget = MAX_TOTAL_LOCAL_VALUES.saturating_sub(self.total_local_values);
        let ensure_val_slot = |local_values: &mut Vec<AirValue>,
                               vid: ValueId,
                               ty: TypeId|
         -> Result<(), AirError> {
            if vid >= mod_val_count {
                let lidx = vid - mod_val_count;
                if lidx >= MAX_VALUES || lidx >= total_local_budget {
                    return Err(AirError::Bitcode(
                        "cumulative function local value budget exceeded".to_string(),
                    ));
                }
                if lidx >= local_values.len() {
                    local_values.resize(
                        lidx + 1,
                        AirValue {
                            ty: 0,
                            kind: AirValueKind::ForwardRef,
                        },
                    );
                }
                if matches!(local_values[lidx].kind, AirValueKind::ForwardRef) {
                    local_values[lidx].ty = ty;
                }
            }
            Ok(())
        };

        let get_val_ty = |types_len: usize,
                          module_values: &[AirValue],
                          local_values: &[AirValue],
                          vid: ValueId|
         -> Result<TypeId, AirError> {
            let ty = if vid < module_values.len() {
                module_values[vid].ty
            } else {
                local_values
                    .get(vid - module_values.len())
                    .map(|v| v.ty)
                    .ok_or_else(|| AirError::Bitcode(format!("value {vid} out of range")))?
            };
            if ty >= types_len {
                return Err(AirError::Bitcode(format!("type {ty} out of range")));
            }
            Ok(ty)
        };

        let read_val_type_pair = |ops: &[u64],
                                  idx: &mut usize,
                                  cur_id: usize,
                                  types_len: usize,
                                  module_values: &[AirValue],
                                  local_values: &mut Vec<AirValue>|
         -> Result<(ValueId, TypeId), AirError> {
            let raw = *ops
                .get(*idx)
                .ok_or_else(|| AirError::Bitcode("truncated value operand".to_string()))?;
            *idx += 1;
            let vid = (cur_id as u32).wrapping_sub(raw as u32) as usize;
            if vid >= MAX_VALUES {
                return Err(AirError::Bitcode("decoded value ID exceeds cap".to_string()));
            }
            if vid >= cur_id {
                let ty = usize::try_from(
                    *ops.get(*idx)
                        .ok_or_else(|| AirError::Bitcode("missing forward-ref type".to_string()))?,
                )
                .map_err(|_| AirError::Bitcode("forward-ref type overflow".to_string()))?;
                *idx += 1;
                if ty >= types_len {
                    return Err(AirError::Bitcode("forward-ref type out of bounds".to_string()));
                }
                ensure_val_slot(local_values, vid, ty)?;
                Ok((vid, ty))
            } else {
                let ty = get_val_ty(types_len, module_values, local_values, vid)?;
                Ok((vid, ty))
            }
        };

        let read_rel_val = |ops: &[u64], idx: &mut usize, cur_id: usize| -> Result<ValueId, AirError> {
            let raw = *ops
                .get(*idx)
                .ok_or_else(|| AirError::Bitcode("truncated relative value".to_string()))?;
            *idx += 1;
            let vid = (cur_id as u32).wrapping_sub(raw as u32) as usize;
            if vid >= MAX_VALUES {
                return Err(AirError::Bitcode("relative value ID exceeds cap".to_string()));
            }
            Ok(vid)
        };

        loop {
            match reader.next_item_ref()? {
                StreamItemRef::SubBlock {
                    id,
                    code_len,
                    end_bit,
                } => match id {
                    CONSTANTS_BLOCK_ID => {
                        reader.enter_subblock(id, code_len, end_bit)?;
                        let mut fn_consts = Vec::new();
                        self.parse_constants_block(reader, &mut fn_consts)?;
                        for c in fn_consts {
                            if local_values.len() >= MAX_VALUES {
                                return Err(AirError::Bitcode(
                                    "function constant value cap exceeded".to_string(),
                                ));
                            }
                            let lidx = next_val_id - mod_val_count;
                            if lidx >= total_local_budget {
                                return Err(AirError::Bitcode(
                                    "function constant value budget exceeded".to_string(),
                                ));
                            }
                            if lidx == local_values.len() {
                                local_values.push(c);
                            } else {
                                ensure_val_slot(&mut local_values, next_val_id, c.ty)?;
                                local_values[lidx] = c;
                            }
                            next_val_id += 1;
                        }
                    }
                    _ => reader.skip_subblock(end_bit)?,
                },
                StreamItemRef::Record(rec) => {
                    if rec.code == FUNC_CODE_DECLAREBLOCKS {
                        if !blocks.is_empty() {
                            return Err(AirError::Bitcode(
                                "duplicate FUNC_CODE_DECLAREBLOCKS".to_string(),
                            ));
                        }
                        let n = usize::try_from(rec.ops.first().copied().unwrap_or(0))
                            .map_err(|_| AirError::Bitcode("DECLAREBLOCKS count overflow".to_string()))?;
                        if n == 0 || n > MAX_BLOCKS {
                            return Err(AirError::Bitcode(format!(
                                "invalid function basic block count {n}"
                            )));
                        }
                        blocks = vec![AirBasicBlock::default(); n];
                        cur_bb = 0;
                        continue;
                    }
                    // Skip debug/operand-bundle metadata records
                    if matches!(rec.code, 33 | 35 | 55 | 60..=66) {
                        continue;
                    }
                    if cur_bb >= blocks.len() {
                        return Err(AirError::Bitcode(
                            "instruction outside declared basic blocks".to_string(),
                        ));
                    }
                    inst_count += 1;
                    if inst_count > MAX_INSTS {
                        return Err(AirError::Bitcode(
                            "function instruction budget exceeded".to_string(),
                        ));
                    }

                    let cur_id = next_val_id;
                    let mut op_i = 0usize;
                    let mut produced_ty: Option<TypeId> = None;

                    let inst = match rec.code {
                        FUNC_CODE_INST_BINOP => {
                            let (lhs, ty) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            let rhs = read_rel_val(rec.ops, &mut op_i, cur_id)?;
                            let opcode = *rec
                                .ops
                                .get(op_i)
                                .ok_or_else(|| AirError::Bitcode("BINOP missing opcode".to_string()))?;
                            let op = decode_bin_op(opcode, self.is_fp_type(ty, 0))?;
                            produced_ty = Some(ty);
                            AirInst::BinOp {
                                result: cur_id,
                                ty,
                                op,
                                lhs,
                                rhs,
                            }
                        }
                        FUNC_CODE_INST_UNOP => {
                            let (operand, ty) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            let opcode = *rec
                                .ops
                                .get(op_i)
                                .ok_or_else(|| AirError::Bitcode("UNOP missing opcode".to_string()))?;
                            let op = match opcode {
                                0 => UnOp::FNeg,
                                _ => {
                                    return Err(AirError::Bitcode(format!(
                                        "unsupported unary opcode {opcode}"
                                    )));
                                }
                            };
                            produced_ty = Some(ty);
                            AirInst::UnOp {
                                result: cur_id,
                                ty,
                                op,
                                operand,
                            }
                        }
                        FUNC_CODE_INST_CAST => {
                            let (operand, _) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            let dst_ty = *rec
                                .ops
                                .get(op_i)
                                .ok_or_else(|| AirError::Bitcode("CAST missing dest ty".to_string()))?
                                as TypeId;
                            let opc = *rec
                                .ops
                                .get(op_i + 1)
                                .ok_or_else(|| AirError::Bitcode("CAST missing opcode".to_string()))?;
                            if dst_ty >= self.types.len() {
                                return Err(AirError::Bitcode("CAST dest ty OOB".to_string()));
                            }
                            let op = decode_cast_op(opc)?;
                            produced_ty = Some(dst_ty);
                            AirInst::Cast {
                                result: cur_id,
                                ty: dst_ty,
                                op,
                                operand,
                            }
                        }
                        FUNC_CODE_INST_CMP | FUNC_CODE_INST_CMP2 => {
                            let (lhs, op_ty) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            let rhs = read_rel_val(rec.ops, &mut op_i, cur_id)?;
                            let pred_raw = *rec
                                .ops
                                .get(op_i)
                                .ok_or_else(|| AirError::Bitcode("CMP missing predicate".to_string()))?;
                            let pred = decode_cmp_pred(pred_raw)?;
                            let res_ty = match self.types.get(op_ty) {
                                Some(AirType::Vector { len, .. }) => self.get_or_add_vec_i1_type(*len)?,
                                _ => self.get_or_add_i1_type()?,
                            };
                            produced_ty = Some(res_ty);
                            AirInst::Cmp {
                                result: cur_id,
                                ty: res_ty,
                                pred,
                                lhs,
                                rhs,
                            }
                        }
                        FUNC_CODE_INST_SELECT => {
                            let (true_val, ty) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            let false_val = read_rel_val(rec.ops, &mut op_i, cur_id)?;
                            let cond = read_rel_val(rec.ops, &mut op_i, cur_id)?;
                            produced_ty = Some(ty);
                            AirInst::Select {
                                result: cur_id,
                                ty,
                                cond,
                                true_val,
                                false_val,
                            }
                        }
                        FUNC_CODE_INST_VSELECT => {
                            let (true_val, ty) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            let false_val = read_rel_val(rec.ops, &mut op_i, cur_id)?;
                            let (cond, _) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            produced_ty = Some(ty);
                            AirInst::Select {
                                result: cur_id,
                                ty,
                                cond,
                                true_val,
                                false_val,
                            }
                        }
                        FUNC_CODE_INST_LOAD | FUNC_CODE_INST_LOADATOMIC => {
                            let (ptr, ptr_ty) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            let remaining = rec.ops.len().saturating_sub(op_i);
                            let expect_explicit_ty = if rec.code == FUNC_CODE_INST_LOAD {
                                remaining >= 3
                            } else {
                                remaining >= 5
                            };
                            let ty = if expect_explicit_ty {
                                let t = rec.ops[op_i] as TypeId;
                                op_i += 1;
                                if t >= self.types.len() {
                                    return Err(AirError::Bitcode("LOAD type OOB".to_string()));
                                }
                                t
                            } else {
                                match self.types.get(ptr_ty) {
                                    Some(AirType::Pointer {
                                        pointee: Some(p), ..
                                    }) => *p,
                                    _ => {
                                        return Err(AirError::Bitcode(
                                            "LOAD on opaque ptr missing explicit type".to_string(),
                                        ));
                                    }
                                }
                            };
                            let align_enc = rec.ops.get(op_i).copied().unwrap_or(0) as u32;
                            let align = if align_enc == 0 {
                                0
                            } else {
                                1u32.checked_shl(align_enc - 1).unwrap_or(0)
                            };
                            produced_ty = Some(ty);
                            if rec.code == FUNC_CODE_INST_LOADATOMIC {
                                let ordering = rec.ops.get(op_i + 2).copied().unwrap_or(0) as u8;
                                AirInst::AtomicLoad {
                                    result: cur_id,
                                    ty,
                                    ptr,
                                    align,
                                    ordering,
                                }
                            } else {
                                AirInst::Load {
                                    result: cur_id,
                                    ty,
                                    ptr,
                                    align,
                                }
                            }
                        }
                        FUNC_CODE_INST_STORE
                        | FUNC_CODE_INST_STORE_OLD
                        | FUNC_CODE_INST_STOREATOMIC
                        | FUNC_CODE_INST_STOREATOMIC_OLD => {
                            let (ptr, _) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            let (val, _) = if matches!(
                                rec.code,
                                FUNC_CODE_INST_STORE | FUNC_CODE_INST_STOREATOMIC
                            ) {
                                read_val_type_pair(
                                    rec.ops,
                                    &mut op_i,
                                    cur_id,
                                    self.types.len(),
                                    &self.module_values,
                                    &mut local_values,
                                )?
                            } else {
                                let v = read_rel_val(rec.ops, &mut op_i, cur_id)?;
                                (v, 0)
                            };
                            let align_enc = rec.ops.get(op_i).copied().unwrap_or(0) as u32;
                            let align = if align_enc == 0 {
                                0
                            } else {
                                1u32.checked_shl(align_enc - 1).unwrap_or(0)
                            };
                            if matches!(
                                rec.code,
                                FUNC_CODE_INST_STOREATOMIC | FUNC_CODE_INST_STOREATOMIC_OLD
                            ) {
                                let ordering = rec.ops.get(op_i + 2).copied().unwrap_or(0) as u8;
                                AirInst::AtomicStore {
                                    ptr,
                                    val,
                                    align,
                                    ordering,
                                }
                            } else {
                                AirInst::Store { ptr, val, align }
                            }
                        }
                        FUNC_CODE_INST_GEP
                        | FUNC_CODE_INST_GEP_OLD
                        | FUNC_CODE_INST_INBOUNDS_GEP_OLD => {
                            let source_elem_ty = if rec.code == FUNC_CODE_INST_GEP {
                                if rec.ops.len() < 3 {
                                    return Err(AirError::Bitcode("GEP truncated".to_string()));
                                }
                                // op0 = inbounds/flags, op1 = explicit source element type
                                let ety = rec.ops[1] as TypeId;
                                op_i = 2;
                                if ety >= self.types.len() {
                                    return Err(AirError::Bitcode("GEP source elem ty OOB".to_string()));
                                }
                                Some(ety)
                            } else {
                                None
                            };
                            let (base, base_ty) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            let mut indices = Vec::new();
                            while op_i < rec.ops.len() {
                                let (idx_v, _) = read_val_type_pair(
                                    rec.ops,
                                    &mut op_i,
                                    cur_id,
                                    self.types.len(),
                                    &self.module_values,
                                    &mut local_values,
                                )?;
                                indices.push(idx_v);
                            }
                            let (addr_space, base_pointee) = match self.types.get(base_ty) {
                                Some(AirType::Pointer {
                                    pointee,
                                    addr_space,
                                }) => (*addr_space, *pointee),
                                _ => (0, None),
                            };
                            // Preserve indexed element pointee type for typed-pointer AIR v1 GEP_OLD chains.
                            let mut res_elem_ty = source_elem_ty.or(base_pointee);
                            if let Some(mut cur_t) = res_elem_ty {
                                for &idx_v in indices.iter().skip(1) {
                                    let cidx = if idx_v < self.module_values.len() {
                                        match self.module_values[idx_v].kind {
                                            AirValueKind::Const(AirConst::Int(n)) => Some(n as usize),
                                            AirValueKind::Const(AirConst::Null) => Some(0),
                                            _ => None,
                                        }
                                    } else {
                                        local_values
                                            .get(idx_v - mod_val_count)
                                            .and_then(|v| match v.kind {
                                                AirValueKind::Const(AirConst::Int(n)) => {
                                                    Some(n as usize)
                                                }
                                                AirValueKind::Const(AirConst::Null) => Some(0),
                                                _ => None,
                                            })
                                    };
                                    match self.types.get(cur_t) {
                                        Some(AirType::Array { elem, .. })
                                        | Some(AirType::Vector { elem, .. }) => {
                                            cur_t = *elem;
                                        }
                                        Some(AirType::Struct { fields, .. }) => {
                                            if let Some(fi) = cidx.and_then(|i| fields.get(i).copied())
                                            {
                                                cur_t = fi;
                                            } else {
                                                res_elem_ty = None;
                                                break;
                                            }
                                        }
                                        _ => {
                                            res_elem_ty = None;
                                            break;
                                        }
                                    }
                                }
                                if res_elem_ty.is_some() {
                                    res_elem_ty = Some(cur_t);
                                }
                            }
                            let res_ty = self.get_or_add_ptr_type(res_elem_ty, addr_space)?;
                            produced_ty = Some(res_ty);
                            AirInst::Gep {
                                result: cur_id,
                                ty: res_ty,
                                source_elem_ty,
                                base,
                                indices,
                            }
                        }
                        FUNC_CODE_INST_ALLOCA => {
                            if rec.ops.len() < 4 {
                                return Err(AirError::Bitcode("ALLOCA truncated".to_string()));
                            }
                            let alloc_ty = usize::try_from(rec.ops[0])
                                .map_err(|_| AirError::Bitcode("ALLOCA type overflow".to_string()))?;
                            if alloc_ty >= self.types.len() {
                                return Err(AirError::Bitcode("ALLOCA type OOB".to_string()));
                            }
                            // rec.ops[1] = size type, rec.ops[2] = absolute/relative count value ID
                            let count = usize::try_from(rec.ops[2])
                                .map_err(|_| AirError::Bitcode("ALLOCA count id overflow".to_string()))?;
                            let align_field = rec.ops[3];
                            let explicit_ty = (align_field & (1 << 6)) != 0;
                            let eff_alloc_ty = if explicit_ty {
                                alloc_ty
                            } else {
                                match self.types.get(alloc_ty) {
                                    Some(AirType::Pointer {
                                        pointee: Some(p), ..
                                    }) => *p,
                                    _ => alloc_ty,
                                }
                            };
                            let res_ty = self.get_or_add_ptr_type(Some(eff_alloc_ty), 0)?;
                            produced_ty = Some(res_ty);
                            AirInst::Alloca {
                                result: cur_id,
                                ty: res_ty,
                                alloc_ty: eff_alloc_ty,
                                count,
                            }
                        }
                        FUNC_CODE_INST_PHI => {
                            if rec.ops.is_empty() {
                                return Err(AirError::Bitcode("PHI empty".to_string()));
                            }
                            let ty = usize::try_from(rec.ops[0])
                                .map_err(|_| AirError::Bitcode("PHI type overflow".to_string()))?;
                            if ty >= self.types.len() {
                                return Err(AirError::Bitcode("PHI type OOB".to_string()));
                            }
                            let mut incoming = Vec::new();
                            let mut i = 1usize;
                            while i + 1 < rec.ops.len() {
                                let rel = decode_sign_rotated(rec.ops[i]);
                                let vid_i128 = i128::from(cur_id as u64) - i128::from(rel);
                                if vid_i128 < 0 || vid_i128 >= MAX_VALUES as i128 {
                                    return Err(AirError::Bitcode(
                                        "PHI incoming value OOB".to_string(),
                                    ));
                                }
                                let vid = vid_i128 as usize;
                                let pred_bb = usize::try_from(rec.ops[i + 1]).map_err(|_| {
                                    AirError::Bitcode("PHI block id overflow".to_string())
                                })?;
                                if pred_bb >= blocks.len() {
                                    return Err(AirError::Bitcode(
                                        "PHI incoming block OOB".to_string(),
                                    ));
                                }
                                ensure_val_slot(&mut local_values, vid, ty)?;
                                incoming.push((vid, pred_bb));
                                i += 2;
                            }
                            produced_ty = Some(ty);
                            AirInst::Phi {
                                result: cur_id,
                                ty,
                                incoming,
                            }
                        }
                        FUNC_CODE_INST_CALL => {
                            if rec.ops.len() < 3 {
                                return Err(AirError::Bitcode("CALL truncated".to_string()));
                            }
                            // op0 = param attrs, op1 = cc/flags
                            let cc_info = rec.ops[1];
                            op_i = 2;
                            // Bit 17 = CALL_FMF -> skip 1 fast-math flags operand
                            if (cc_info & (1 << 17)) != 0 {
                                op_i += 1;
                            }
                            let explicit_fnty = if (cc_info & (1 << 15)) != 0 {
                                let fty = *rec.ops.get(op_i).ok_or_else(|| {
                                    AirError::Bitcode("CALL missing explicit fnty".to_string())
                                })? as TypeId;
                                op_i += 1;
                                Some(fty)
                            } else {
                                None
                            };
                            let (callee, callee_ty) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            let fn_ty_id = explicit_fnty.unwrap_or_else(|| {
                                match self.types.get(callee_ty) {
                                    Some(AirType::Pointer {
                                        pointee: Some(p), ..
                                    }) => *p,
                                    _ => callee_ty,
                                }
                            });
                            let (ret_ty, param_tys) = match self.types.get(fn_ty_id) {
                                Some(AirType::Function { ret, params, .. }) => (*ret, params.clone()),
                                _ => {
                                    return Err(AirError::Bitcode(
                                        "CALL callee is not a function type".to_string(),
                                    ));
                                }
                            };
                            let mut args = Vec::with_capacity(param_tys.len());
                            for &pty in &param_tys {
                                if op_i >= rec.ops.len() {
                                    break;
                                }
                                if matches!(self.types.get(pty), Some(AirType::Metadata)) {
                                    // Metadata argument occupies 1 raw operand (not a relative value).
                                    let raw_md = rec.ops[op_i] as ValueId;
                                    op_i += 1;
                                    args.push(raw_md);
                                } else {
                                    // Fixed parameters encode ONLY relative value ID (type known from FTy).
                                    let av = read_rel_val(rec.ops, &mut op_i, cur_id)?;
                                    ensure_val_slot(&mut local_values, av, pty)?;
                                    args.push(av);
                                }
                            }
                            while op_i < rec.ops.len() {
                                let (av, _) = read_val_type_pair(
                                    rec.ops,
                                    &mut op_i,
                                    cur_id,
                                    self.types.len(),
                                    &self.module_values,
                                    &mut local_values,
                                )?;
                                args.push(av);
                            }
                            let is_void = matches!(self.types.get(ret_ty), Some(AirType::Void));
                            let result = if is_void {
                                None
                            } else {
                                produced_ty = Some(ret_ty);
                                Some(cur_id)
                            };
                            AirInst::Call {
                                result,
                                ty: ret_ty,
                                callee,
                                args,
                            }
                        }
                        FUNC_CODE_INST_EXTRACTELT => {
                            let (vec, vec_ty) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            let (index, _) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            let elem_ty = match self.types.get(vec_ty) {
                                Some(AirType::Vector { elem, .. }) => *elem,
                                _ => {
                                    return Err(AirError::Bitcode(
                                        "EXTRACTELT on non-vector".to_string(),
                                    ));
                                }
                            };
                            produced_ty = Some(elem_ty);
                            AirInst::ExtractElement {
                                result: cur_id,
                                ty: elem_ty,
                                vec,
                                index,
                            }
                        }
                        FUNC_CODE_INST_INSERTELT => {
                            let (vec, vec_ty) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            let elem = read_rel_val(rec.ops, &mut op_i, cur_id)?;
                            let (index, _) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            produced_ty = Some(vec_ty);
                            AirInst::InsertElement {
                                result: cur_id,
                                ty: vec_ty,
                                vec,
                                elem,
                                index,
                            }
                        }
                        FUNC_CODE_INST_SHUFFLEVEC => {
                            let (v1, v1_ty) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            let v2 = read_rel_val(rec.ops, &mut op_i, cur_id)?;
                            let (mask, mask_ty) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            let elem_ty = match self.types.get(v1_ty) {
                                Some(AirType::Vector { elem, .. }) => *elem,
                                _ => {
                                    return Err(AirError::Bitcode(
                                        "SHUFFLEVEC on non-vector".to_string(),
                                    ));
                                }
                            };
                            let out_len = match self.types.get(mask_ty) {
                                Some(AirType::Vector { len, .. }) => *len,
                                _ => 1,
                            };
                            let res_ty = if out_len <= 1 {
                                elem_ty
                            } else {
                                let existing = self.types.iter().position(|t| {
                                    matches!(t, AirType::Vector { elem, len } if *elem == elem_ty && *len == out_len)
                                });
                                if let Some(id) = existing {
                                    id
                                } else {
                                    if self.types.len() >= MAX_TYPES {
                                        return Err(AirError::Bitcode(
                                            "type table exceeds limit".to_string(),
                                        ));
                                    }
                                    let id = self.types.len();
                                    self.types.push(AirType::Vector {
                                        elem: elem_ty,
                                        len: out_len,
                                    });
                                    id
                                }
                            };
                            produced_ty = Some(res_ty);
                            AirInst::ShuffleVector {
                                result: cur_id,
                                ty: res_ty,
                                v1,
                                v2,
                                mask,
                            }
                        }
                        FUNC_CODE_INST_EXTRACTVAL => {
                            let (agg, mut ty) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            let mut indices = Vec::new();
                            while op_i < rec.ops.len() {
                                let idx = rec.ops[op_i] as u32;
                                op_i += 1;
                                indices.push(idx);
                                ty = match self.types.get(ty) {
                                    Some(AirType::Struct { fields, .. }) => {
                                        *fields.get(idx as usize).ok_or_else(|| {
                                            AirError::Bitcode(
                                                "EXTRACTVAL struct index OOB".to_string(),
                                            )
                                        })?
                                    }
                                    Some(AirType::Array { elem, .. }) => *elem,
                                    _ => {
                                        return Err(AirError::Bitcode(
                                            "EXTRACTVAL on non-aggregate".to_string(),
                                        ));
                                    }
                                };
                            }
                            produced_ty = Some(ty);
                            AirInst::ExtractValue {
                                result: cur_id,
                                ty,
                                agg,
                                indices,
                            }
                        }
                        FUNC_CODE_INST_INSERTVAL => {
                            let (agg, agg_ty) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            let (elem, _) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            let indices = rec.ops[op_i..].iter().map(|&v| v as u32).collect();
                            produced_ty = Some(agg_ty);
                            AirInst::InsertValue {
                                result: cur_id,
                                ty: agg_ty,
                                agg,
                                elem,
                                indices,
                            }
                        }
                        FUNC_CODE_INST_FREEZE => {
                            let (val, ty) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            produced_ty = Some(ty);
                            AirInst::Freeze {
                                result: cur_id,
                                ty,
                                val,
                            }
                        }
                        FUNC_CODE_INST_ATOMICRMW | FUNC_CODE_INST_ATOMICRMW_OLD => {
                            let (ptr, _) = read_val_type_pair(
                                rec.ops,
                                &mut op_i,
                                cur_id,
                                self.types.len(),
                                &self.module_values,
                                &mut local_values,
                            )?;
                            let (val, ty) = if rec.code == FUNC_CODE_INST_ATOMICRMW {
                                read_val_type_pair(
                                    rec.ops,
                                    &mut op_i,
                                    cur_id,
                                    self.types.len(),
                                    &self.module_values,
                                    &mut local_values,
                                )?
                            } else {
                                let v = read_rel_val(rec.ops, &mut op_i, cur_id)?;
                                let t = get_val_ty(
                                    self.types.len(),
                                    &self.module_values,
                                    &local_values,
                                    v,
                                )?;
                                (v, t)
                            };
                            let op_raw = *rec
                                .ops
                                .get(op_i)
                                .ok_or_else(|| AirError::Bitcode("ATOMICRMW missing op".to_string()))?;
                            let op = decode_rmw_op(op_raw)?;
                            let ordering = rec.ops.get(op_i + 2).copied().unwrap_or(0) as u8;
                            produced_ty = Some(ty);
                            AirInst::AtomicRmw {
                                result: cur_id,
                                ty,
                                op,
                                ptr,
                                val,
                                ordering,
                            }
                        }
                        FUNC_CODE_INST_FENCE => AirInst::Fence,
                        FUNC_CODE_INST_RET => {
                            let val = if rec.ops.is_empty() {
                                None
                            } else {
                                let (v, _) = read_val_type_pair(
                                    rec.ops,
                                    &mut op_i,
                                    cur_id,
                                    self.types.len(),
                                    &self.module_values,
                                    &mut local_values,
                                )?;
                                Some(v)
                            };
                            AirInst::Ret { val }
                        }
                        FUNC_CODE_INST_BR => {
                            if rec.ops.len() == 1 {
                                let dest = rec.ops[0] as BlockId;
                                if dest >= blocks.len() {
                                    return Err(AirError::Bitcode("BR target OOB".to_string()));
                                }
                                AirInst::Br { dest }
                            } else if rec.ops.len() >= 3 {
                                let true_dest = rec.ops[0] as BlockId;
                                let false_dest = rec.ops[1] as BlockId;
                                op_i = 2;
                                let cond = read_rel_val(rec.ops, &mut op_i, cur_id)?;
                                if true_dest >= blocks.len() || false_dest >= blocks.len() {
                                    return Err(AirError::Bitcode("CondBR target OOB".to_string()));
                                }
                                AirInst::CondBr {
                                    cond,
                                    true_dest,
                                    false_dest,
                                }
                            } else {
                                return Err(AirError::Bitcode("malformed BR record".to_string()));
                            }
                        }
                        FUNC_CODE_INST_SWITCH => {
                            if rec.ops.len() < 3 {
                                return Err(AirError::Bitcode("SWITCH truncated".to_string()));
                            }
                            let _cond_ty = rec.ops[0];
                            op_i = 1;
                            let cond = read_rel_val(rec.ops, &mut op_i, cur_id)?;
                            let default_dest = rec.ops[op_i] as BlockId;
                            op_i += 1;
                            if default_dest >= blocks.len() {
                                return Err(AirError::Bitcode("SWITCH default BB OOB".to_string()));
                            }
                            let mut cases = Vec::new();
                            while op_i + 1 < rec.ops.len() {
                                let val_id = rec.ops[op_i] as ValueId;
                                let dest = rec.ops[op_i + 1] as BlockId;
                                op_i += 2;
                                if dest >= blocks.len() {
                                    return Err(AirError::Bitcode("SWITCH case BB OOB".to_string()));
                                }
                                let cval = match self
                                    .module_values
                                    .get(val_id)
                                    .or_else(|| {
                                        val_id
                                            .checked_sub(mod_val_count)
                                            .and_then(|l| local_values.get(l))
                                    })
                                    .map(|v| &v.kind)
                                {
                                    Some(AirValueKind::Const(AirConst::Int(n))) => *n,
                                    Some(AirValueKind::Const(AirConst::Null)) => 0,
                                    _ => {
                                        return Err(AirError::Bitcode(
                                            "SWITCH case value not integer constant".to_string(),
                                        ));
                                    }
                                };
                                cases.push((cval, dest));
                            }
                            AirInst::Switch {
                                cond,
                                default_dest,
                                cases,
                            }
                        }
                        FUNC_CODE_INST_UNREACHABLE => AirInst::Unreachable,
                        other => {
                            return Err(AirError::Bitcode(format!(
                                "unsupported LLVM function instruction record code {other}"
                            )));
                        }
                    };

                    if let Some(ty) = produced_ty {
                        let lidx = next_val_id - mod_val_count;
                        if lidx >= MAX_VALUES || lidx >= total_local_budget {
                            return Err(AirError::Bitcode(
                                "function value table limit exceeded".to_string(),
                            ));
                        }
                        if lidx == local_values.len() {
                            local_values.push(AirValue {
                                ty,
                                kind: AirValueKind::Inst,
                            });
                        } else {
                            ensure_val_slot(&mut local_values, next_val_id, ty)?;
                            local_values[lidx] = AirValue {
                                ty,
                                kind: AirValueKind::Inst,
                            };
                        }
                        next_val_id += 1;
                    }

                    let is_term = inst.is_terminator();
                    blocks[cur_bb].insts.push(inst);
                    if is_term {
                        cur_bb += 1;
                    }
                }
                StreamItemRef::EndBlock => {
                    self.total_local_values = self
                        .total_local_values
                        .saturating_add(local_values.len());
                    let f = &mut self.functions[fn_idx];
                    f.blocks = blocks;
                    f.local_values = local_values;
                    f.arg_value_base = mod_val_count;
                    return Ok(());
                }
            }
        }
    }

    fn resolve_strtab(&self, range: (usize, usize)) -> Result<String, AirError> {
        let (off, len) = range;
        let end = off
            .checked_add(len)
            .ok_or_else(|| AirError::Bitcode("strtab range overflow".to_string()))?;
        let slice = self
            .strtab
            .get(off..end)
            .ok_or_else(|| AirError::Bitcode("strtab range out of bounds".to_string()))?;
        Ok(String::from_utf8_lossy(slice).into_owned())
    }

    fn finish(mut self) -> Result<AirModule, AirError> {
        let strtab_res: Vec<Option<String>> = self
            .globals
            .iter()
            .map(|g| {
                if let Some(r) = g.strtab_range {
                    self.resolve_strtab(r).ok()
                } else {
                    self.v1_value_names.get(&g.value_id).cloned()
                }
            })
            .collect();
        for (g, name) in self.globals.iter_mut().zip(strtab_res) {
            if let Some(n) = name {
                g.name = n;
            }
        }

        let fn_names: Vec<Option<String>> = self
            .functions
            .iter()
            .map(|f| {
                if let Some(r) = f.strtab_range {
                    self.resolve_strtab(r).ok()
                } else {
                    self.v1_value_names.get(&f.value_id).cloned()
                }
            })
            .collect();
        for (f, name) in self.functions.iter_mut().zip(fn_names) {
            if let Some(n) = name {
                f.name = n;
            }
        }

        Ok(AirModule {
            types: self.types,
            globals: self.globals,
            functions: self.functions,
            module_values: self.module_values,
            metadata: self.metadata,
            named_metadata: self.named_metadata,
            sections: self.sections,
            target_triple: self.target_triple,
            data_layout: self.data_layout,
        })
    }
}

const VBR6_DATA_MASK: u64 = 0x1F;
const VBR6_CONT_BIT: u64 = 0x20;

/// Read a bit-packed 6-bit VBR integer from `METADATA_STRINGS` length table
/// (identical to LLVM's `SimpleBitstreamCursor::ReadVBR(6)`).
fn read_blob_vbr6(blob: &[u8], bit_pos: &mut usize, bit_limit: usize) -> Result<u64, AirError> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        if bit_pos.saturating_add(6) > bit_limit {
            return Err(AirError::Bitcode(
                "METADATA_STRINGS length table truncated".to_string(),
            ));
        }
        let mut chunk = 0u64;
        for b in 0..6 {
            let p = *bit_pos + b;
            let bit = ((blob[p >> 3] >> (p & 7)) & 1) as u64;
            chunk |= bit << b;
        }
        *bit_pos += 6;
        let data = chunk & VBR6_DATA_MASK;
        if shift < 64 {
            val |= data << shift;
        }
        if (chunk & VBR6_CONT_BIT) == 0 {
            return Ok(val);
        }
        shift += 5;
        if shift >= 64 {
            return Err(AirError::Bitcode("METADATA_STRINGS VBR6 overflow".to_string()));
        }
    }
}

fn decode_bin_op(code: u64, is_fp: bool) -> Result<BinOp, AirError> {
    match (code, is_fp) {
        (0, false) => Ok(BinOp::Add),
        (0, true) => Ok(BinOp::FAdd),
        (1, false) => Ok(BinOp::Sub),
        (1, true) => Ok(BinOp::FSub),
        (2, false) => Ok(BinOp::Mul),
        (2, true) => Ok(BinOp::FMul),
        (3, false) => Ok(BinOp::UDiv),
        (4, false) => Ok(BinOp::SDiv),
        (4, true) => Ok(BinOp::FDiv),
        (5, false) => Ok(BinOp::URem),
        (6, false) => Ok(BinOp::SRem),
        (6, true) => Ok(BinOp::FRem),
        (7, false) => Ok(BinOp::Shl),
        (8, false) => Ok(BinOp::LShr),
        (9, false) => Ok(BinOp::AShr),
        (10, false) => Ok(BinOp::And),
        (11, false) => Ok(BinOp::Or),
        (12, false) => Ok(BinOp::Xor),
        _ => Err(AirError::Bitcode(format!(
            "unsupported binary opcode {code} (fp={is_fp})"
        ))),
    }
}

fn decode_cast_op(code: u64) -> Result<CastOp, AirError> {
    match code {
        0 => Ok(CastOp::Trunc),
        1 => Ok(CastOp::ZExt),
        2 => Ok(CastOp::SExt),
        3 => Ok(CastOp::FpToUi),
        4 => Ok(CastOp::FpToSi),
        5 => Ok(CastOp::UiToFp),
        6 => Ok(CastOp::SiToFp),
        7 => Ok(CastOp::FpTrunc),
        8 => Ok(CastOp::FpExt),
        9 => Ok(CastOp::PtrToInt),
        10 => Ok(CastOp::IntToPtr),
        11 => Ok(CastOp::BitCast),
        12 => Ok(CastOp::AddrSpaceCast),
        _ => Err(AirError::Bitcode(format!("unsupported cast opcode {code}"))),
    }
}

fn decode_cmp_pred(code: u64) -> Result<CmpPred, AirError> {
    match code {
        0 => Ok(CmpPred::FFalse),
        1 => Ok(CmpPred::FOeq),
        2 => Ok(CmpPred::FOgt),
        3 => Ok(CmpPred::FOge),
        4 => Ok(CmpPred::FOlt),
        5 => Ok(CmpPred::FOle),
        6 => Ok(CmpPred::FOne),
        7 => Ok(CmpPred::FOrd),
        8 => Ok(CmpPred::FUno),
        9 => Ok(CmpPred::FUeq),
        10 => Ok(CmpPred::FUgt),
        11 => Ok(CmpPred::FUge),
        12 => Ok(CmpPred::FUlt),
        13 => Ok(CmpPred::FUle),
        14 => Ok(CmpPred::FUne),
        15 => Ok(CmpPred::FTrue),
        32 => Ok(CmpPred::IEq),
        33 => Ok(CmpPred::INe),
        34 => Ok(CmpPred::IUgt),
        35 => Ok(CmpPred::IUge),
        36 => Ok(CmpPred::IUlt),
        37 => Ok(CmpPred::IUle),
        38 => Ok(CmpPred::ISgt),
        39 => Ok(CmpPred::ISge),
        40 => Ok(CmpPred::ISlt),
        41 => Ok(CmpPred::ISle),
        _ => Err(AirError::Bitcode(format!("unsupported cmp predicate {code}"))),
    }
}

fn decode_rmw_op(code: u64) -> Result<AtomicRmwOp, AirError> {
    match code {
        0 => Ok(AtomicRmwOp::Xchg),
        1 => Ok(AtomicRmwOp::Add),
        2 => Ok(AtomicRmwOp::Sub),
        3 => Ok(AtomicRmwOp::And),
        5 => Ok(AtomicRmwOp::Or),
        6 => Ok(AtomicRmwOp::Xor),
        7 => Ok(AtomicRmwOp::Max),
        8 => Ok(AtomicRmwOp::Min),
        9 => Ok(AtomicRmwOp::UMax),
        10 => Ok(AtomicRmwOp::UMin),
        _ => Err(AirError::Bitcode(format!(
            "unsupported atomicrmw operation {code}"
        ))),
    }
}
