// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust Apple `.metallib` (MTLB and Mach-O FAT) container parser.

use crate::error::AirError;

pub const METALLIB_MAX_BYTES: usize = 32 * 1024 * 1024;
pub const METALLIB_MAX_FUNCS: usize = 4096;
pub const METALLIB_MAX_BITCODE_BYTES: usize = 16 * 1024 * 1024;
pub const METALLIB_MAX_NAME_LEN: usize = 127;

pub const METALLIB_FN_VERTEX: u8 = 0;
pub const METALLIB_FN_FRAGMENT: u8 = 1;
pub const METALLIB_FN_COMPUTE: u8 = 2;

const MTLB_HEADER_SIZE: usize = 88;
const FAT_MAX_ARCHS: usize = 32;
const BITCODE_WRAPPER_MAGIC: u32 = 0x0B17_C0DE;

/// Function entry sliced directly out of a parsed Apple `.metallib` archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetallibFunc<'a> {
    pub name: &'a str,
    pub fn_type: u8,
    pub bitcode: &'a [u8],
}

/// Owned inspection metadata for a single `.metallib` function entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetallibFuncInfo {
    pub name: String,
    pub fn_type: u8,
    pub bitcode_len: usize,
}

/// Parsed Apple `.metallib` container index borrowing bitcode slices from the input buffer.
#[derive(Debug, Clone)]
pub struct MetallibArchive<'a> {
    pub functions: Vec<MetallibFunc<'a>>,
}

impl<'a> MetallibArchive<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self, AirError> {
        if data.len() < MTLB_HEADER_SIZE || data.len() > METALLIB_MAX_BYTES {
            return Err(AirError::Metallib("metallib size out of bounds".to_string()));
        }

        let slice = locate_mtlb_slice(data)?;
        if slice.len() < MTLB_HEADER_SIZE || &slice[..4] != b"MTLB" {
            return Err(AirError::Metallib("truncated MTLB header".to_string()));
        }

        let declared_sz = read_le64(slice, 16)?;
        if declared_sz < MTLB_HEADER_SIZE as u64 || declared_sz > slice.len() as u64 {
            return Err(AirError::Metallib(
                "MTLB declared file size exceeds buffer".to_string(),
            ));
        }

        let fn_off = read_le64(slice, 24)?;
        let fn_sz = read_le64(slice, 32)?;
        let bc_off = read_le64(slice, 72)?;
        let bc_sz = read_le64(slice, 80)?;

        if fn_off < MTLB_HEADER_SIZE as u64
            || fn_off > declared_sz
            || declared_sz - fn_off < 4
            || fn_sz > declared_sz - fn_off - 4
        {
            return Err(AirError::Metallib(
                "MTLB function list bounds invalid".to_string(),
            ));
        }
        if bc_off < MTLB_HEADER_SIZE as u64
            || bc_off > declared_sz
            || bc_sz > declared_sz - bc_off
        {
            return Err(AirError::Metallib(
                "MTLB bitcode section bounds invalid".to_string(),
            ));
        }

        let fn_off_usize = usize::try_from(fn_off)
            .map_err(|_| AirError::Metallib("function list offset overflow".to_string()))?;
        let fn_sz_usize = usize::try_from(fn_sz)
            .map_err(|_| AirError::Metallib("function list size overflow".to_string()))?;
        let bc_off_usize = usize::try_from(bc_off)
            .map_err(|_| AirError::Metallib("bitcode offset overflow".to_string()))?;

        let fn_count = read_le32(slice, fn_off_usize)? as usize;
        if fn_count > METALLIB_MAX_FUNCS {
            return Err(AirError::Metallib(
                "MTLB function count exceeds limit".to_string(),
            ));
        }
        if fn_count == 0 {
            return Ok(Self {
                functions: Vec::new(),
            });
        }

        let fn_entries = &slice[fn_off_usize + 4..fn_off_usize + 4 + fn_sz_usize];
        let mut functions = Vec::with_capacity(fn_count.min(256));
        let mut pos = 0usize;

        for _ in 0..fn_count {
            if fn_entries.len().saturating_sub(pos) < 4 {
                return Err(AirError::Metallib(
                    "MTLB function entry truncated".to_string(),
                ));
            }
            let entry_sz = read_le32(fn_entries, pos)? as usize;
            if entry_sz < 4 || entry_sz > fn_entries.len() - pos {
                return Err(AirError::Metallib(
                    "MTLB function entry size invalid".to_string(),
                ));
            }
            let entry_end = pos + entry_sz;
            let mut cur = pos + 4;

            let mut name_opt: Option<&'a str> = None;
            let mut fn_type_opt: Option<u8> = None;
            let mut bc_rel_off_opt: Option<u64> = None;
            let mut mdsz_opt: Option<u64> = None;

            while cur.saturating_add(4) <= entry_end {
                let tag = &fn_entries[cur..cur + 4];
                cur += 4;
                if tag == b"ENDT" {
                    break;
                }
                if entry_end - cur < 2 {
                    return Err(AirError::Metallib(
                        "MTLB tag length truncated".to_string(),
                    ));
                }
                let tlen = read_le16(fn_entries, cur)? as usize;
                cur += 2;
                if tlen > entry_end - cur {
                    return Err(AirError::Metallib(
                        "MTLB tag value exceeds entry bounds".to_string(),
                    ));
                }
                let val = &fn_entries[cur..cur + tlen];
                cur += tlen;

                match tag {
                    b"NAME" => {
                        let mut nlen = val.len();
                        while nlen > 0 && val[nlen - 1] == 0 {
                            nlen -= 1;
                        }
                        if nlen == 0 || nlen > METALLIB_MAX_NAME_LEN || val[..nlen].contains(&0) {
                            return Err(AirError::Metallib(
                                "MTLB function name invalid".to_string(),
                            ));
                        }
                        if val[..nlen].iter().any(|&c| c < 0x20 || c == 0x7F) {
                            return Err(AirError::Metallib(
                                "MTLB function name contains control characters".to_string(),
                            ));
                        }
                        let name = std::str::from_utf8(&val[..nlen]).map_err(|_| {
                            AirError::Metallib("MTLB function name not valid UTF-8".to_string())
                        })?;
                        name_opt = Some(name);
                    }
                    b"TYPE" => {
                        if val.is_empty() {
                            return Err(AirError::Metallib("MTLB TYPE tag empty".to_string()));
                        }
                        fn_type_opt = Some(val[0]);
                    }
                    b"OFFT" => {
                        if val.len() != 24 {
                            return Err(AirError::Metallib(
                                "MTLB OFFT tag size invalid".to_string(),
                            ));
                        }
                        bc_rel_off_opt = Some(read_le64(val, 16)?);
                    }
                    b"MDSZ" => {
                        if val.len() != 8 {
                            return Err(AirError::Metallib(
                                "MTLB MDSZ tag size invalid".to_string(),
                            ));
                        }
                        mdsz_opt = Some(read_le64(val, 0)?);
                    }
                    _ => {}
                }
            }

            pos = entry_end;

            let name = name_opt
                .ok_or_else(|| AirError::Metallib("MTLB entry missing NAME tag".to_string()))?;
            let fn_type = fn_type_opt
                .ok_or_else(|| AirError::Metallib("MTLB entry missing TYPE tag".to_string()))?;
            let bc_rel_off = bc_rel_off_opt
                .ok_or_else(|| AirError::Metallib("MTLB entry missing OFFT tag".to_string()))?;

            if bc_rel_off > bc_sz {
                return Err(AirError::Metallib(
                    "MTLB bitcode offset out of range".to_string(),
                ));
            }
            let avail = bc_sz - bc_rel_off;
            let raw_len = mdsz_opt.unwrap_or(avail);
            if raw_len == 0 || raw_len > avail || raw_len > METALLIB_MAX_BITCODE_BYTES as u64 {
                return Err(AirError::Metallib(
                    "MTLB bitcode slice length out of range".to_string(),
                ));
            }

            let start = bc_off_usize
                .checked_add(usize::try_from(bc_rel_off).map_err(|_| {
                    AirError::Metallib("MTLB bitcode offset overflow".to_string())
                })?)
                .ok_or_else(|| AirError::Metallib("MTLB bitcode start overflow".to_string()))?;
            let len = usize::try_from(raw_len)
                .map_err(|_| AirError::Metallib("MTLB bitcode len overflow".to_string()))?;
            let end = start
                .checked_add(len)
                .ok_or_else(|| AirError::Metallib("MTLB bitcode end overflow".to_string()))?;
            let raw_slice = slice
                .get(start..end)
                .ok_or_else(|| AirError::Metallib("MTLB bitcode slice OOB".to_string()))?;
            let bitcode = unwrap_bitcode_slice(raw_slice)?;

            functions.push(MetallibFunc {
                name,
                fn_type,
                bitcode,
            });
        }

        Ok(Self { functions })
    }

    pub fn compute_names(&self) -> Vec<&'a str> {
        self.functions
            .iter()
            .filter(|f| f.fn_type == METALLIB_FN_COMPUTE)
            .map(|f| f.name)
            .collect()
    }

    pub fn find_compute(&self, name: &str) -> Option<MetallibFunc<'a>> {
        self.functions
            .iter()
            .copied()
            .find(|f| f.fn_type == METALLIB_FN_COMPUTE && f.name == name)
    }

    pub fn inspect_entries(&self) -> Vec<MetallibFuncInfo> {
        self.functions
            .iter()
            .map(|f| MetallibFuncInfo {
                name: f.name.to_string(),
                fn_type: f.fn_type,
                bitcode_len: f.bitcode.len(),
            })
            .collect()
    }
}

/// Human-readable label for a Metal function type code.
pub fn fn_type_name(fn_type: u8) -> &'static str {
    match fn_type {
        METALLIB_FN_VERTEX => "vertex",
        METALLIB_FN_FRAGMENT => "fragment",
        METALLIB_FN_COMPUTE => "compute",
        _ => "unknown",
    }
}

/// Unwrap either raw LLVM bitcode (`BC\xC0\xDE`) or a Darwin `0x0B17C0DE` bitcode wrapper.
pub fn unwrap_bitcode_slice(raw: &[u8]) -> Result<&[u8], AirError> {
    if raw.len() < 4 || raw.len() > METALLIB_MAX_BITCODE_BYTES {
        return Err(AirError::Metallib("bitcode slice out of bounds".to_string()));
    }
    if is_raw_bitcode_magic(raw) {
        return Ok(raw);
    }
    if raw.len() >= 20 && read_le32(raw, 0)? == BITCODE_WRAPPER_MAGIC {
        let inner_off = read_le32(raw, 8)? as usize;
        let inner_sz = read_le32(raw, 12)? as usize;
        if inner_off < 20
            || !(4..=METALLIB_MAX_BITCODE_BYTES).contains(&inner_sz)
            || inner_off > raw.len()
            || inner_sz > raw.len() - inner_off
        {
            return Err(AirError::Metallib(
                "bitcode wrapper bounds invalid".to_string(),
            ));
        }
        let inner = &raw[inner_off..inner_off + inner_sz];
        if !is_raw_bitcode_magic(inner) {
            return Err(AirError::Metallib(
                "bitcode wrapper inner magic invalid".to_string(),
            ));
        }
        return Ok(inner);
    }
    Err(AirError::Metallib("invalid bitcode magic".to_string()))
}

fn is_raw_bitcode_magic(p: &[u8]) -> bool {
    p.len() >= 4 && p[0] == 0x42 && p[1] == 0x43 && p[2] == 0xC0 && p[3] == 0xDE
}

fn locate_mtlb_slice(data: &[u8]) -> Result<&[u8], AirError> {
    if data.len() >= 4 && &data[..4] == b"MTLB" {
        return Ok(data);
    }
    if data.len() < 8 {
        return Err(AirError::Metallib("metallib data truncated".to_string()));
    }
    let magic_be = read_be32(data, 0)?;
    let is_fat32 =
        magic_be == 0xCAFE_BABE || magic_be == 0xBEBA_FECA || magic_be == 0xCBFE_BABE;
    let is_fat64 = magic_be == 0xCAFE_BABF || magic_be == 0xBFBA_FECA;
    if !is_fat32 && !is_fat64 {
        return Err(AirError::Metallib(
            "invalid metallib magic (expected MTLB or Mach-O FAT)".to_string(),
        ));
    }
    let big_endian =
        magic_be == 0xCAFE_BABE || magic_be == 0xCAFE_BABF || magic_be == 0xCBFE_BABE;
    let nfat = if big_endian {
        read_be32(data, 4)?
    } else {
        read_le32(data, 4)?
    } as usize;
    if nfat == 0 || nfat > FAT_MAX_ARCHS {
        return Err(AirError::Metallib(
            "invalid Mach-O FAT slice count".to_string(),
        ));
    }
    let entry_sz = if is_fat64 { 32 } else { 20 };
    if nfat > (data.len() - 8) / entry_sz {
        return Err(AirError::Metallib(
            "truncated Mach-O FAT table".to_string(),
        ));
    }
    for i in 0..nfat {
        let base = 8 + i * entry_sz;
        let (off, sz) = if is_fat64 {
            if big_endian {
                (read_be64(data, base + 8)?, read_be64(data, base + 16)?)
            } else {
                (read_le64(data, base + 8)?, read_le64(data, base + 16)?)
            }
        } else if big_endian {
            (
                read_be32(data, base + 8)? as u64,
                read_be32(data, base + 12)? as u64,
            )
        } else {
            (
                read_le32(data, base + 8)? as u64,
                read_le32(data, base + 12)? as u64,
            )
        };
        if off > data.len() as u64
            || sz < MTLB_HEADER_SIZE as u64
            || sz > (data.len() as u64) - off
        {
            continue;
        }
        let s = off as usize;
        let e = s + (sz as usize);
        if &data[s..s + 4] == b"MTLB" {
            return Ok(&data[s..e]);
        }
    }
    Err(AirError::Metallib(
        "Mach-O FAT archive does not contain an MTLB slice".to_string(),
    ))
}

fn read_le16(b: &[u8], off: usize) -> Result<u16, AirError> {
    let end = off
        .checked_add(2)
        .ok_or_else(|| AirError::Metallib("offset overflow reading u16".to_string()))?;
    let arr: [u8; 2] = b
        .get(off..end)
        .ok_or_else(|| AirError::Metallib("unexpected EOF reading u16".to_string()))?
        .try_into()
        .unwrap();
    Ok(u16::from_le_bytes(arr))
}

fn read_le32(b: &[u8], off: usize) -> Result<u32, AirError> {
    let end = off
        .checked_add(4)
        .ok_or_else(|| AirError::Metallib("offset overflow reading u32".to_string()))?;
    let arr: [u8; 4] = b
        .get(off..end)
        .ok_or_else(|| AirError::Metallib("unexpected EOF reading u32".to_string()))?
        .try_into()
        .unwrap();
    Ok(u32::from_le_bytes(arr))
}

fn read_le64(b: &[u8], off: usize) -> Result<u64, AirError> {
    let end = off
        .checked_add(8)
        .ok_or_else(|| AirError::Metallib("offset overflow reading u64".to_string()))?;
    let arr: [u8; 8] = b
        .get(off..end)
        .ok_or_else(|| AirError::Metallib("unexpected EOF reading u64".to_string()))?
        .try_into()
        .unwrap();
    Ok(u64::from_le_bytes(arr))
}

fn read_be32(b: &[u8], off: usize) -> Result<u32, AirError> {
    let end = off
        .checked_add(4)
        .ok_or_else(|| AirError::Metallib("offset overflow reading be32".to_string()))?;
    let arr: [u8; 4] = b
        .get(off..end)
        .ok_or_else(|| AirError::Metallib("unexpected EOF reading be32".to_string()))?
        .try_into()
        .unwrap();
    Ok(u32::from_be_bytes(arr))
}

fn read_be64(b: &[u8], off: usize) -> Result<u64, AirError> {
    let end = off
        .checked_add(8)
        .ok_or_else(|| AirError::Metallib("offset overflow reading be64".to_string()))?;
    let arr: [u8; 8] = b
        .get(off..end)
        .ok_or_else(|| AirError::Metallib("unexpected EOF reading be64".to_string()))?
        .try_into()
        .unwrap();
    Ok(u64::from_be_bytes(arr))
}
