// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Hardened pure-Rust LLVM Bitstream format reader (zero unsafe).

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::error::AirError;
use crate::metallib::RAW_BC_MAGIC;

const RAW_BC_MAGIC_BITS: usize = RAW_BC_MAGIC.len() * 8;

pub const BLOCKINFO_BLOCK_ID: u32 = 0;

const END_BLOCK: u32 = 0;
const ENTER_SUBBLOCK: u32 = 1;
const DEFINE_ABBREV: u32 = 2;
const UNABBREV_RECORD: u32 = 3;
const FIRST_APPLICATION_ABBREV: u32 = 4;

const BLOCKINFO_CODE_SETBID: u32 = 1;

const MAX_BLOCK_DEPTH: usize = 32;
const MAX_ABBREVS_PER_BLOCK: usize = 1024;
const MAX_BLOCKINFO_BIDS: usize = 64;
const MAX_ABBREV_OPS: usize = 256;
const MAX_RECORD_OPS: usize = 65_536;
const MAX_BLOB_BYTES: usize = 16 * 1024 * 1024;
const MAX_TOTAL_RECORDS: usize = 500_000;
const MAX_TOTAL_DECODED_OPS: usize = 4_194_304;

const CHAR6_TABLE: &[u8; 64] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._";

#[derive(Debug, Clone)]
pub enum AbbrevOp {
    Literal(u64),
    Fixed(u32),
    Vbr(u32),
    Array(Box<AbbrevOp>),
    Char6,
    Blob,
}

#[derive(Debug, Clone)]
pub struct Abbrev {
    pub ops: Vec<AbbrevOp>,
}

#[derive(Debug, Clone, Copy)]
enum FastAbbrevOp {
    Literal(u64),
    Fixed(u32),
    Vbr(u32),
    Char6,
    Blob,
    ArrayFixed(u32),
    ArrayVbr(u32),
    ArrayChar6,
}

#[derive(Debug, Clone)]
struct FastAbbrev {
    ops: Vec<FastAbbrevOp>,
}

#[derive(Debug, Clone)]
pub struct BitRecord<'a> {
    pub code: u32,
    pub ops: Vec<u64>,
    pub blob: Option<&'a [u8]>,
}

#[derive(Debug, Clone, Copy)]
pub struct BitRecordRef<'a, 'b> {
    pub code: u32,
    pub ops: &'b [u64],
    pub blob: Option<&'a [u8]>,
}

#[derive(Debug, Clone)]
pub enum StreamItem<'a> {
    SubBlock {
        id: u32,
        code_len: u32,
        end_bit: usize,
    },
    Record(BitRecord<'a>),
    EndBlock,
}

#[derive(Debug, Clone, Copy)]
pub enum StreamItemRef<'a, 'b> {
    SubBlock {
        id: u32,
        code_len: u32,
        end_bit: usize,
    },
    Record(BitRecordRef<'a, 'b>),
    EndBlock,
}

struct BlockFrame {
    code_len: u32,
    end_bit: usize,
    inherited_abbrevs: Arc<Vec<FastAbbrev>>,
    local_abbrevs: Vec<FastAbbrev>,
}

impl BlockFrame {
    #[inline]
    fn total_abbrevs(&self) -> usize {
        self.inherited_abbrevs.len() + self.local_abbrevs.len()
    }

    #[inline]
    fn get_abbrev(&self, idx: usize) -> Option<&FastAbbrev> {
        let base_len = self.inherited_abbrevs.len();
        if idx < base_len {
            self.inherited_abbrevs.get(idx)
        } else {
            self.local_abbrevs.get(idx - base_len)
        }
    }
}

pub struct BitstreamReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
    frames: Vec<BlockFrame>,
    blockinfo_abbrevs: BTreeMap<u32, Arc<Vec<FastAbbrev>>>,
    empty_abbrevs: Arc<Vec<FastAbbrev>>,
    scratch_ops: Vec<u64>,
    record_count: usize,
    total_decoded_ops: usize,
}

impl<'a> BitstreamReader<'a> {
    pub fn new(raw: &'a [u8]) -> Result<Self, AirError> {
        if raw.len() < RAW_BC_MAGIC.len() || raw[..RAW_BC_MAGIC.len()] != RAW_BC_MAGIC {
            return Err(AirError::Bitstream("invalid LLVM IR bitcode magic".to_string()));
        }
        let total_bits = raw
            .len()
            .checked_mul(8)
            .ok_or_else(|| AirError::Bitstream("bitcode size bit overflow".to_string()))?;
        Ok(Self {
            data: raw,
            bit_pos: RAW_BC_MAGIC_BITS,
            total_bits,
            frames: Vec::with_capacity(8),
            blockinfo_abbrevs: BTreeMap::new(),
            empty_abbrevs: Arc::new(Vec::new()),
            scratch_ops: Vec::with_capacity(32),
            record_count: 0,
            total_decoded_ops: 0,
        })
    }

    fn charge_ops(&mut self, count: usize) -> Result<(), AirError> {
        self.total_decoded_ops = self.total_decoded_ops.saturating_add(count);
        if self.total_decoded_ops > MAX_TOTAL_DECODED_OPS {
            return Err(AirError::Bitstream(
                "bitcode total decoded operand budget exceeded".to_string(),
            ));
        }
        Ok(())
    }

    pub fn at_end(&self) -> bool {
        self.bit_pos >= self.total_bits
    }

    pub fn cur_bit_pos(&self) -> usize {
        self.bit_pos
    }

    #[inline(always)]
    pub fn read_bits(&mut self, width: u32) -> Result<u64, AirError> {
        if width == 0 {
            return Ok(0);
        }
        if width > 64 {
            return Err(AirError::Bitstream(format!("invalid bit width {width}")));
        }
        let w = width as usize;
        let next = self
            .bit_pos
            .checked_add(w)
            .ok_or_else(|| AirError::Bitstream("bit position overflow".to_string()))?;
        if next > self.total_bits {
            return Err(AirError::Bitstream("unexpected EOF in bitstream".to_string()));
        }
        let byte_idx = self.bit_pos >> 3;
        let bit_in_byte = self.bit_pos & 7;
        // Fast 64-bit word extraction: when w <= 56 and >= 8 bytes remain,
        // bit_in_byte + w <= 63 so all requested bits lie in one little-endian u64.
        if w <= 56 && byte_idx + 8 <= self.data.len() {
            let word = u64::from_le_bytes(
                self.data[byte_idx..byte_idx + 8]
                    .try_into()
                    .expect("8-byte slice"),
            );
            let mask = (1u64 << w) - 1;
            self.bit_pos = next;
            return Ok((word >> bit_in_byte) & mask);
        }
        let mut out = 0u64;
        let mut bits_read = 0usize;
        while bits_read < w {
            let b_idx = self.bit_pos >> 3;
            let b_in = self.bit_pos & 7;
            let avail = (8 - b_in).min(w - bits_read);
            let mask = ((1u16 << avail) - 1) as u8;
            let chunk = ((self.data[b_idx] >> b_in) & mask) as u64;
            out |= chunk << bits_read;
            self.bit_pos += avail;
            bits_read += avail;
        }
        Ok(out)
    }

    #[inline]
    pub fn read_vbr(&mut self, width: u32) -> Result<u64, AirError> {
        if !(2..=32).contains(&width) {
            return Err(AirError::Bitstream(format!("invalid VBR width {width}")));
        }
        let data_bits = width - 1;
        let cont_mask = 1u64 << data_bits;
        let data_mask = cont_mask - 1;
        let piece0 = self.read_bits(width)?;
        if (piece0 & cont_mask) == 0 {
            return Ok(piece0);
        }
        let mut result = piece0 & data_mask;
        let mut shift = data_bits;
        for _ in 1..64 {
            let piece = self.read_bits(width)?;
            let val = piece & data_mask;
            if shift < 64 {
                result |= val << shift;
            } else if val != 0 {
                return Err(AirError::Bitstream("VBR integer overflow (>64 bits)".to_string()));
            }
            if (piece & cont_mask) == 0 {
                return Ok(result);
            }
            shift = shift
                .checked_add(data_bits)
                .ok_or_else(|| AirError::Bitstream("VBR shift overflow".to_string()))?;
            if shift >= 64 + data_bits {
                return Err(AirError::Bitstream("VBR encoding too long".to_string()));
            }
        }
        Err(AirError::Bitstream("unterminated VBR".to_string()))
    }

    pub fn align32(&mut self) -> Result<(), AirError> {
        let rem = self.bit_pos & 31;
        if rem != 0 {
            let pad = 32 - rem;
            let next = self
                .bit_pos
                .checked_add(pad)
                .ok_or_else(|| AirError::Bitstream("align32 overflow".to_string()))?;
            if next > self.total_bits {
                return Err(AirError::Bitstream("align32 past EOF".to_string()));
            }
            self.bit_pos = next;
        }
        Ok(())
    }

    fn current_code_len(&self) -> u32 {
        self.frames.last().map_or(2, |f| f.code_len)
    }

    fn read_abbrev_def(&mut self) -> Result<FastAbbrev, AirError> {
        let num_ops = usize::try_from(self.read_vbr(5)?)
            .map_err(|_| AirError::Bitstream("abbrev op count overflow".to_string()))?;
        if num_ops == 0 || num_ops > MAX_ABBREV_OPS {
            return Err(AirError::Bitstream(format!(
                "invalid abbrev operand count {num_ops}"
            )));
        }
        let mut ops = Vec::with_capacity(num_ops);
        let mut i = 0;
        while i < num_ops {
            let is_lit = self.read_bits(1)?;
            if is_lit == 1 {
                let v = self.read_vbr(8)?;
                ops.push(FastAbbrevOp::Literal(v));
                i += 1;
            } else {
                let enc = self.read_bits(3)?;
                match enc {
                    1 => {
                        let w = u32::try_from(self.read_vbr(5)?)
                            .map_err(|_| AirError::Bitstream("abbrev Fixed width overflow".to_string()))?;
                        if w > 64 {
                            return Err(AirError::Bitstream("abbrev Fixed width > 64".to_string()));
                        }
                        ops.push(FastAbbrevOp::Fixed(w));
                        i += 1;
                    }
                    2 => {
                        let w = u32::try_from(self.read_vbr(5)?)
                            .map_err(|_| AirError::Bitstream("abbrev VBR width overflow".to_string()))?;
                        if !(2..=32).contains(&w) {
                            return Err(AirError::Bitstream("abbrev VBR width invalid".to_string()));
                        }
                        ops.push(FastAbbrevOp::Vbr(w));
                        i += 1;
                    }
                    3 => {
                        // Array must be second-to-last operand; next operand specifies element encoding.
                        // Zero-bit element encodings (Literal / Fixed(0)) are rejected to prevent
                        // zero-input allocation amplification bombs.
                        if i + 2 != num_ops {
                            return Err(AirError::Bitstream(
                                "abbrev Array must be penultimate operand".to_string(),
                            ));
                        }
                        let elem_is_lit = self.read_bits(1)?;
                        if elem_is_lit == 1 {
                            return Err(AirError::Bitstream(
                                "zero-bit Literal array element encoding rejected".to_string(),
                            ));
                        }
                        let eenc = self.read_bits(3)?;
                        let arr_op = match eenc {
                            1 => {
                                let w = u32::try_from(self.read_vbr(5)?).map_err(|_| {
                                    AirError::Bitstream("array Fixed width overflow".to_string())
                                })?;
                                if w == 0 || w > 64 {
                                    return Err(AirError::Bitstream(
                                        "array Fixed width must be in 1..=64".to_string(),
                                    ));
                                }
                                FastAbbrevOp::ArrayFixed(w)
                            }
                            2 => {
                                let w = u32::try_from(self.read_vbr(5)?).map_err(|_| {
                                    AirError::Bitstream("array VBR width overflow".to_string())
                                })?;
                                if !(2..=32).contains(&w) {
                                    return Err(AirError::Bitstream(
                                        "array VBR width invalid".to_string(),
                                    ));
                                }
                                FastAbbrevOp::ArrayVbr(w)
                            }
                            4 => FastAbbrevOp::ArrayChar6,
                            _ => {
                                return Err(AirError::Bitstream(
                                    "invalid array element encoding".to_string(),
                                ));
                            }
                        };
                        ops.push(arr_op);
                        i += 2;
                    }
                    4 => {
                        ops.push(FastAbbrevOp::Char6);
                        i += 1;
                    }
                    5 => {
                        if i + 1 != num_ops {
                            return Err(AirError::Bitstream(
                                "abbrev Blob must be final operand".to_string(),
                            ));
                        }
                        ops.push(FastAbbrevOp::Blob);
                        i += 1;
                    }
                    _ => {
                        return Err(AirError::Bitstream(format!(
                            "unknown abbrev encoding {enc}"
                        )));
                    }
                }
            }
        }
        Ok(FastAbbrev { ops })
    }

    #[inline(always)]
    fn read_scalar_abbrev_op(&mut self, op: FastAbbrevOp) -> Result<u64, AirError> {
        match op {
            FastAbbrevOp::Literal(v) => Ok(v),
            FastAbbrevOp::Fixed(w) => self.read_bits(w),
            FastAbbrevOp::Vbr(w) => self.read_vbr(w),
            FastAbbrevOp::Char6 => {
                let idx = self.read_bits(6)? as usize;
                Ok(CHAR6_TABLE[idx & 63] as u64)
            }
            FastAbbrevOp::ArrayFixed(_)
            | FastAbbrevOp::ArrayVbr(_)
            | FastAbbrevOp::ArrayChar6
            | FastAbbrevOp::Blob => Err(AirError::Bitstream(
                "unexpected compound abbrev operand".to_string(),
            )),
        }
    }

    fn read_abbreviated_record_into(
        &mut self,
        abbrev_id: u32,
    ) -> Result<(u32, Option<&'a [u8]>), AirError> {
        let idx = (abbrev_id - FIRST_APPLICATION_ABBREV) as usize;
        let mut stack_ops = [FastAbbrevOp::Char6; 16];
        let mut heap_ops: Vec<FastAbbrevOp> = Vec::new();
        let op_len;
        {
            let abbrev = self
                .frames
                .last()
                .and_then(|f| f.get_abbrev(idx))
                .ok_or_else(|| AirError::Bitstream(format!("invalid abbrev ID {abbrev_id}")))?;
            op_len = abbrev.ops.len();
            if op_len == 0 {
                return Err(AirError::Bitstream("empty abbrev".to_string()));
            }
            if op_len <= stack_ops.len() {
                stack_ops[..op_len].copy_from_slice(&abbrev.ops);
            } else {
                heap_ops.extend_from_slice(&abbrev.ops);
            }
        }
        let abbrev_ops: &[FastAbbrevOp] = if op_len <= stack_ops.len() {
            &stack_ops[..op_len]
        } else {
            &heap_ops
        };

        let code = u32::try_from(self.read_scalar_abbrev_op(abbrev_ops[0])?)
            .map_err(|_| AirError::Bitstream("abbrev record code overflow".to_string()))?;
        self.scratch_ops.clear();
        let mut blob: Option<&'a [u8]> = None;

        for &op in &abbrev_ops[1..] {
            match op {
                FastAbbrevOp::ArrayFixed(w) => {
                    let count = usize::try_from(self.read_vbr(6)?)
                        .map_err(|_| AirError::Bitstream("abbrev array count overflow".to_string()))?;
                    if self.scratch_ops.len().saturating_add(count) > MAX_RECORD_OPS {
                        return Err(AirError::Bitstream(
                            "abbreviated array exceeds operand cap".to_string(),
                        ));
                    }
                    self.charge_ops(count)?;
                    self.scratch_ops.reserve(count.min(256));
                    for _ in 0..count {
                        let v = self.read_bits(w)?;
                        self.scratch_ops.push(v);
                    }
                }
                FastAbbrevOp::ArrayVbr(w) => {
                    let count = usize::try_from(self.read_vbr(6)?)
                        .map_err(|_| AirError::Bitstream("abbrev array count overflow".to_string()))?;
                    if self.scratch_ops.len().saturating_add(count) > MAX_RECORD_OPS {
                        return Err(AirError::Bitstream(
                            "abbreviated array exceeds operand cap".to_string(),
                        ));
                    }
                    self.charge_ops(count)?;
                    self.scratch_ops.reserve(count.min(256));
                    for _ in 0..count {
                        let v = self.read_vbr(w)?;
                        self.scratch_ops.push(v);
                    }
                }
                FastAbbrevOp::ArrayChar6 => {
                    let count = usize::try_from(self.read_vbr(6)?)
                        .map_err(|_| AirError::Bitstream("abbrev array count overflow".to_string()))?;
                    if self.scratch_ops.len().saturating_add(count) > MAX_RECORD_OPS {
                        return Err(AirError::Bitstream(
                            "abbreviated array exceeds operand cap".to_string(),
                        ));
                    }
                    self.charge_ops(count)?;
                    self.scratch_ops.reserve(count.min(256));
                    for _ in 0..count {
                        let c = self.read_bits(6)? as usize;
                        self.scratch_ops.push(CHAR6_TABLE[c & 63] as u64);
                    }
                }
                FastAbbrevOp::Blob => {
                    let byte_len = usize::try_from(self.read_vbr(6)?)
                        .map_err(|_| AirError::Bitstream("blob length overflow".to_string()))?;
                    if byte_len > MAX_BLOB_BYTES {
                        return Err(AirError::Bitstream(
                            "bitstream blob exceeds size cap".to_string(),
                        ));
                    }
                    self.align32()?;
                    let byte_off = self.bit_pos >> 3;
                    let byte_end = byte_off
                        .checked_add(byte_len)
                        .ok_or_else(|| AirError::Bitstream("blob end overflow".to_string()))?;
                    if byte_end > self.data.len() {
                        return Err(AirError::Bitstream("blob extends past EOF".to_string()));
                    }
                    blob = Some(&self.data[byte_off..byte_end]);
                    self.bit_pos = byte_end
                        .checked_mul(8)
                        .ok_or_else(|| AirError::Bitstream("blob bit_pos overflow".to_string()))?;
                    self.align32()?;
                }
                _ => {
                    if self.scratch_ops.len() >= MAX_RECORD_OPS {
                        return Err(AirError::Bitstream(
                            "record exceeds operand cap".to_string(),
                        ));
                    }
                    self.charge_ops(1)?;
                    let v = self.read_scalar_abbrev_op(op)?;
                    self.scratch_ops.push(v);
                }
            }
        }
        Ok((code, blob))
    }

    pub fn enter_subblock(&mut self, id: u32, code_len: u32, end_bit: usize) -> Result<(), AirError> {
        if self.frames.len() >= MAX_BLOCK_DEPTH {
            return Err(AirError::Bitstream("block nesting depth exceeded".to_string()));
        }
        if !(2..=32).contains(&code_len) || end_bit < self.bit_pos || end_bit > self.total_bits {
            return Err(AirError::Bitstream("invalid subblock parameters".to_string()));
        }
        let inherited_abbrevs = self
            .blockinfo_abbrevs
            .get(&id)
            .cloned()
            .unwrap_or_else(|| Arc::clone(&self.empty_abbrevs));
        self.frames.push(BlockFrame {
            code_len,
            end_bit,
            inherited_abbrevs,
            local_abbrevs: Vec::new(),
        });
        Ok(())
    }

    pub fn skip_subblock(&mut self, end_bit: usize) -> Result<(), AirError> {
        if end_bit < self.bit_pos || end_bit > self.total_bits {
            return Err(AirError::Bitstream("invalid subblock end offset".to_string()));
        }
        self.bit_pos = end_bit;
        Ok(())
    }

    /// Consume a `BLOCKINFO_BLOCK` and register its per-block abbreviations.
    pub fn read_blockinfo(&mut self, code_len: u32, end_bit: usize) -> Result<(), AirError> {
        self.enter_subblock(BLOCKINFO_BLOCK_ID, code_len, end_bit)?;
        let mut cur_bid: Option<u32> = None;
        loop {
            if let Some(frame) = self.frames.last() {
                if self.bit_pos >= frame.end_bit {
                    return Err(AirError::Bitstream(
                        "BLOCKINFO read past subblock end".to_string(),
                    ));
                }
            }
            let abbrev_id = self.read_bits(self.current_code_len())? as u32;
            match abbrev_id {
                END_BLOCK => {
                    self.align32()?;
                    if let Some(frame) = self.frames.pop() {
                        if self.bit_pos != frame.end_bit {
                            return Err(AirError::Bitstream(
                                "BLOCKINFO END_BLOCK offset mismatch".to_string(),
                            ));
                        }
                    }
                    return Ok(());
                }
                ENTER_SUBBLOCK => {
                    return Err(AirError::Bitstream(
                        "unexpected subblock inside BLOCKINFO".to_string(),
                    ));
                }
                DEFINE_ABBREV => {
                    self.record_count += 1;
                    if self.record_count > MAX_TOTAL_RECORDS {
                        return Err(AirError::Bitstream(
                            "bitcode record count budget exceeded".to_string(),
                        ));
                    }
                    let abbrev = self.read_abbrev_def()?;
                    let bid = cur_bid.ok_or_else(|| {
                        AirError::Bitstream("DEFINE_ABBREV before SETBID in BLOCKINFO".to_string())
                    })?;
                    if !self.blockinfo_abbrevs.contains_key(&bid)
                        && self.blockinfo_abbrevs.len() >= MAX_BLOCKINFO_BIDS
                    {
                        return Err(AirError::Bitstream(
                            "BLOCKINFO distinct block ID cap exceeded".to_string(),
                        ));
                    }
                    let arc = self
                        .blockinfo_abbrevs
                        .entry(bid)
                        .or_insert_with(|| Arc::new(Vec::new()));
                    let list = Arc::make_mut(arc);
                    if list.len() >= MAX_ABBREVS_PER_BLOCK {
                        return Err(AirError::Bitstream(
                            "BLOCKINFO abbrev limit exceeded".to_string(),
                        ));
                    }
                    list.push(abbrev);
                }
                UNABBREV_RECORD => {
                    self.record_count += 1;
                    if self.record_count > MAX_TOTAL_RECORDS {
                        return Err(AirError::Bitstream(
                            "bitcode record count budget exceeded".to_string(),
                        ));
                    }
                    let code = u32::try_from(self.read_vbr(6)?)
                        .map_err(|_| AirError::Bitstream("BLOCKINFO code overflow".to_string()))?;
                    let num_ops = usize::try_from(self.read_vbr(6)?)
                        .map_err(|_| AirError::Bitstream("BLOCKINFO ops overflow".to_string()))?;
                    if num_ops > MAX_RECORD_OPS {
                        return Err(AirError::Bitstream(
                            "BLOCKINFO record too large".to_string(),
                        ));
                    }
                    self.charge_ops(num_ops)?;
                    let mut ops = Vec::with_capacity(num_ops.min(256));
                    for _ in 0..num_ops {
                        ops.push(self.read_vbr(6)?);
                    }
                    if code == BLOCKINFO_CODE_SETBID {
                        let bid = u32::try_from(*ops.first().ok_or_else(|| {
                            AirError::Bitstream("SETBID missing block id".to_string())
                        })?)
                        .map_err(|_| AirError::Bitstream("SETBID block id overflow".to_string()))?;
                        cur_bid = Some(bid);
                    }
                }
                _ => {
                    self.record_count += 1;
                    if self.record_count > MAX_TOTAL_RECORDS {
                        return Err(AirError::Bitstream(
                            "bitcode record count budget exceeded".to_string(),
                        ));
                    }
                    let _ = self.read_abbreviated_record_into(abbrev_id)?;
                }
            }
        }
    }

    /// Zero-allocation record reader returning a borrowed slice into an internal scratch buffer.
    pub fn next_item_ref(&mut self) -> Result<StreamItemRef<'a, '_>, AirError> {
        loop {
            if let Some(frame) = self.frames.last() {
                if self.bit_pos >= frame.end_bit {
                    return Err(AirError::Bitstream("read past subblock end".to_string()));
                }
            }
            if self.frames.is_empty() && self.at_end() {
                return Ok(StreamItemRef::EndBlock);
            }
            let cl = self.current_code_len();
            let abbrev_id = self.read_bits(cl)? as u32;
            match abbrev_id {
                END_BLOCK => {
                    self.align32()?;
                    if let Some(frame) = self.frames.pop() {
                        if self.bit_pos != frame.end_bit {
                            return Err(AirError::Bitstream(
                                "subblock END_BLOCK offset mismatch".to_string(),
                            ));
                        }
                    }
                    return Ok(StreamItemRef::EndBlock);
                }
                ENTER_SUBBLOCK => {
                    let id = u32::try_from(self.read_vbr(8)?)
                        .map_err(|_| AirError::Bitstream("subblock id overflow".to_string()))?;
                    let new_cl = u32::try_from(self.read_vbr(4)?).map_err(|_| {
                        AirError::Bitstream("subblock code_len overflow".to_string())
                    })?;
                    if !(2..=32).contains(&new_cl) {
                        return Err(AirError::Bitstream(format!(
                            "invalid subblock code_len {new_cl}"
                        )));
                    }
                    self.align32()?;
                    let num_words = usize::try_from(self.read_bits(32)?).map_err(|_| {
                        AirError::Bitstream("subblock word count overflow".to_string())
                    })?;
                    let block_bits = num_words
                        .checked_mul(32)
                        .ok_or_else(|| AirError::Bitstream("subblock size overflow".to_string()))?;
                    let end_bit = self
                        .bit_pos
                        .checked_add(block_bits)
                        .ok_or_else(|| AirError::Bitstream("subblock end overflow".to_string()))?;
                    if end_bit > self.total_bits {
                        return Err(AirError::Bitstream(
                            "subblock extends past end of bitcode".to_string(),
                        ));
                    }
                    if let Some(parent) = self.frames.last() {
                        if end_bit > parent.end_bit {
                            return Err(AirError::Bitstream(
                                "subblock extends past enclosing block".to_string(),
                            ));
                        }
                    }
                    return Ok(StreamItemRef::SubBlock {
                        id,
                        code_len: new_cl,
                        end_bit,
                    });
                }
                DEFINE_ABBREV => {
                    let abbrev = self.read_abbrev_def()?;
                    let frame = self.frames.last_mut().ok_or_else(|| {
                        AirError::Bitstream("DEFINE_ABBREV at top level".to_string())
                    })?;
                    if frame.total_abbrevs() >= MAX_ABBREVS_PER_BLOCK {
                        return Err(AirError::Bitstream("block abbrev limit exceeded".to_string()));
                    }
                    frame.local_abbrevs.push(abbrev);
                }
                UNABBREV_RECORD => {
                    self.record_count += 1;
                    if self.record_count > MAX_TOTAL_RECORDS {
                        return Err(AirError::Bitstream(
                            "bitcode record count budget exceeded".to_string(),
                        ));
                    }
                    let code = u32::try_from(self.read_vbr(6)?)
                        .map_err(|_| AirError::Bitstream("record code overflow".to_string()))?;
                    let num_ops = usize::try_from(self.read_vbr(6)?)
                        .map_err(|_| AirError::Bitstream("record op count overflow".to_string()))?;
                    if num_ops > MAX_RECORD_OPS {
                        return Err(AirError::Bitstream(
                            "unabbreviated record operand count exceeded".to_string(),
                        ));
                    }
                    self.charge_ops(num_ops)?;
                    self.scratch_ops.clear();
                    self.scratch_ops.reserve(num_ops.min(256));
                    for _ in 0..num_ops {
                        let v = self.read_vbr(6)?;
                        self.scratch_ops.push(v);
                    }
                    return Ok(StreamItemRef::Record(BitRecordRef {
                        code,
                        ops: &self.scratch_ops,
                        blob: None,
                    }));
                }
                _ => {
                    self.record_count += 1;
                    if self.record_count > MAX_TOTAL_RECORDS {
                        return Err(AirError::Bitstream(
                            "bitcode record count budget exceeded".to_string(),
                        ));
                    }
                    let (code, blob) = self.read_abbreviated_record_into(abbrev_id)?;
                    return Ok(StreamItemRef::Record(BitRecordRef {
                        code,
                        ops: &self.scratch_ops,
                        blob,
                    }));
                }
            }
        }
    }

    pub fn next_item(&mut self) -> Result<StreamItem<'a>, AirError> {
        match self.next_item_ref()? {
            StreamItemRef::SubBlock {
                id,
                code_len,
                end_bit,
            } => Ok(StreamItem::SubBlock {
                id,
                code_len,
                end_bit,
            }),
            StreamItemRef::Record(rec) => Ok(StreamItem::Record(BitRecord {
                code: rec.code,
                ops: rec.ops.to_vec(),
                blob: rec.blob,
            })),
            StreamItemRef::EndBlock => Ok(StreamItem::EndBlock),
        }
    }
}
