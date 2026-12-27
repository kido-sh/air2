// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust Apple `.metallib` (MTLB and Mach-O FAT) container parser.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::AirError;

pub const METALLIB_MAX_BYTES: usize = 256 * 1024 * 1024;
pub const METALLIB_MAX_FUNCS: usize = 65536;
pub const METALLIB_MAX_BITCODE_BYTES: usize = 16 * 1024 * 1024;
pub const METALLIB_MAX_NAME_LEN: usize = 512;

pub const METALLIB_FN_VERTEX: u8 = 0;
pub const METALLIB_FN_FRAGMENT: u8 = 1;
pub const METALLIB_FN_COMPUTE: u8 = 2;
pub const METALLIB_FN_VISIBLE: u8 = 4;
pub const METALLIB_FN_INTERSECTION: u8 = 5;

pub const RAW_BC_MAGIC: [u8; 4] = [0x42, 0x43, 0xC0, 0xDE];

const MTLB_HEADER_SIZE: usize = 88;
const MTLB_OFF_FILESZ: usize = 16;
const MTLB_OFF_FN_OFF: usize = 24;
const MTLB_OFF_FN_SZ: usize = 32;
const MTLB_OFF_PUB_OFF: usize = 40;
const MTLB_OFF_PUB_SZ: usize = 48;
const MTLB_OFF_PRIV_OFF: usize = 56;
const MTLB_OFF_PRIV_SZ: usize = 64;
const MTLB_OFF_BC_OFF: usize = 72;
const MTLB_OFF_BC_SZ: usize = 80;
const MTLB_OFFT_LEN: usize = 24;
const MTLB_OFFT_BC_OFF: usize = 16;
const MTLB_MDSZ_LEN: usize = 8;
const MTLB_RLST_LEN: usize = 16;
const MTLB_INIT_CAP: usize = 4096;

const FAT_MAX_ARCHS: usize = 32;
const FAT_HDR_SIZE: usize = 8;
const FAT32_ENTRY_SIZE: usize = 20;
const FAT64_ENTRY_SIZE: usize = 32;
const FAT32_MAGIC_BE: u32 = 0xCAFE_BABE;
const FAT32_MAGIC_LE: u32 = 0xBEBA_FECA;
const FAT32_METAL_BE: u32 = 0xCBFE_BABE;
const FAT64_MAGIC_BE: u32 = 0xCAFE_BABF;
const FAT64_MAGIC_LE: u32 = 0xBFBA_FECA;

const BITCODE_WRAPPER_MAGIC: u32 = 0x0B17_C0DE;
const BC_WRAP_HDR_LEN: usize = 20;
const BC_WRAP_OFF_FIELD: usize = 8;
const BC_WRAP_SZ_FIELD: usize = 12;

const ASCII_PRINT_MIN: u8 = 0x20;
const ASCII_DEL: u8 = 0x7F;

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

        let declared_sz = read_le64(slice, MTLB_OFF_FILESZ)?;
        if declared_sz < MTLB_HEADER_SIZE as u64 || declared_sz > slice.len() as u64 {
            return Err(AirError::Metallib(
                "MTLB declared file size exceeds buffer".to_string(),
            ));
        }

        let fn_off = read_le64(slice, MTLB_OFF_FN_OFF)?;
        let fn_sz = read_le64(slice, MTLB_OFF_FN_SZ)?;
        let bc_off = read_le64(slice, MTLB_OFF_BC_OFF)?;
        let bc_sz = read_le64(slice, MTLB_OFF_BC_SZ)?;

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
        let mut functions = Vec::with_capacity(fn_count.min(MTLB_INIT_CAP));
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
                        if val[..nlen]
                            .iter()
                            .any(|&c| c < ASCII_PRINT_MIN || c == ASCII_DEL)
                        {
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
                        if val.len() != MTLB_OFFT_LEN {
                            return Err(AirError::Metallib(
                                "MTLB OFFT tag size invalid".to_string(),
                            ));
                        }
                        bc_rel_off_opt = Some(read_le64(val, MTLB_OFFT_BC_OFF)?);
                    }
                    b"MDSZ" => {
                        if val.len() != MTLB_MDSZ_LEN {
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

    pub fn vertex_names(&self) -> Vec<&'a str> {
        self.functions
            .iter()
            .filter(|f| f.fn_type == METALLIB_FN_VERTEX)
            .map(|f| f.name)
            .collect()
    }

    pub fn fragment_names(&self) -> Vec<&'a str> {
        self.functions
            .iter()
            .filter(|f| f.fn_type == METALLIB_FN_FRAGMENT)
            .map(|f| f.name)
            .collect()
    }

    pub fn find_compute(&self, name: &str) -> Option<MetallibFunc<'a>> {
        self.find_by_type(name, METALLIB_FN_COMPUTE)
    }

    pub fn find_by_type(&self, name: &str, fn_type: u8) -> Option<MetallibFunc<'a>> {
        self.functions
            .iter()
            .copied()
            .find(|f| f.fn_type == fn_type && f.name == name)
    }

    pub fn find_function(&self, name: &str) -> Option<MetallibFunc<'a>> {
        self.functions.iter().copied().find(|f| f.name == name)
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

/// Selection criteria for extracting a subset of functions from a `.metallib`.
#[derive(Debug, Clone, Default)]
pub struct SubsetSpec {
    /// Exact function names to include.
    pub exact_names: Vec<String>,
    /// Prefix or wildcard (`*` / `?`) patterns matched against function names.
    pub patterns: Vec<String>,
    /// When true, restrict matches to compute kernels only (`METALLIB_FN_COMPUTE`).
    pub compute_only: bool,
    /// When true, strip optional reflection (`RLST`/`RFLT`) payloads to reduce size.
    pub strip_reflection: bool,
}

/// Summary metadata returned by [`extract_metallib_subset_with_spec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubsetReport {
    pub total_input_functions: usize,
    pub matched_functions: Vec<String>,
    pub missing_exact: Vec<String>,
    pub input_bytes: usize,
    pub output_bytes: usize,
}

/// Extract an exact list of named functions from a `.metallib` (or Mach-O FAT
/// archive wrapping `.metallib`) and write a compact, Apple-Metal-valid `.metallib`.
pub fn extract_metallib_subset(data: &[u8], selected_names: &[&str]) -> Result<Vec<u8>, AirError> {
    let spec = SubsetSpec {
        exact_names: selected_names.iter().map(|s| (*s).to_string()).collect(),
        patterns: Vec::new(),
        compute_only: false,
        strip_reflection: false,
    };
    let (bytes, report) = extract_metallib_subset_with_spec(data, &spec)?;
    if !report.missing_exact.is_empty() {
        return Err(AirError::Metallib(format!(
            "requested function(s) not found in metallib: {}",
            report.missing_exact.join(", ")
        )));
    }
    Ok(bytes)
}

/// Extract functions matching `spec` from a `.metallib` (or Mach-O FAT archive)
/// and produce a compact, Apple-Metal-valid `.metallib` preserving headers,
/// public/private metadata (`CNST` function constants), hashes, and optional reflection.
pub fn extract_metallib_subset_with_spec(
    data: &[u8],
    spec: &SubsetSpec,
) -> Result<(Vec<u8>, SubsetReport), AirError> {
    if data.len() < MTLB_HEADER_SIZE || data.len() > METALLIB_MAX_BYTES {
        return Err(AirError::Metallib("metallib size out of bounds".to_string()));
    }

    let slice = locate_mtlb_slice(data)?;
    if slice.len() < MTLB_HEADER_SIZE || &slice[..4] != b"MTLB" {
        return Err(AirError::Metallib("truncated MTLB header".to_string()));
    }

    let declared_sz = read_le64(slice, MTLB_OFF_FILESZ)?;
    if declared_sz < MTLB_HEADER_SIZE as u64 || declared_sz > slice.len() as u64 {
        return Err(AirError::Metallib(
            "MTLB declared file size exceeds buffer".to_string(),
        ));
    }

    let fn_off = read_le64(slice, MTLB_OFF_FN_OFF)?;
    let fn_sz = read_le64(slice, MTLB_OFF_FN_SZ)?;
    let pub_off = read_le64(slice, MTLB_OFF_PUB_OFF)?;
    let pub_sz = read_le64(slice, MTLB_OFF_PUB_SZ)?;
    let priv_off = read_le64(slice, MTLB_OFF_PRIV_OFF)?;
    let priv_sz = read_le64(slice, MTLB_OFF_PRIV_SZ)?;
    let bc_off = read_le64(slice, MTLB_OFF_BC_OFF)?;
    let bc_sz = read_le64(slice, MTLB_OFF_BC_SZ)?;

    if fn_off < MTLB_HEADER_SIZE as u64
        || fn_off > declared_sz
        || declared_sz - fn_off < 4
        || fn_sz > declared_sz - fn_off - 4
    {
        return Err(AirError::Metallib(
            "MTLB function list bounds invalid".to_string(),
        ));
    }
    if pub_sz > 0 && (pub_off > declared_sz || pub_sz > declared_sz - pub_off) {
        return Err(AirError::Metallib(
            "MTLB public metadata section bounds invalid".to_string(),
        ));
    }
    if priv_sz > 0 && (priv_off > declared_sz || priv_sz > declared_sz - priv_off) {
        return Err(AirError::Metallib(
            "MTLB private metadata section bounds invalid".to_string(),
        ));
    }
    if bc_off < MTLB_HEADER_SIZE as u64 || bc_off > declared_sz || bc_sz > declared_sz - bc_off {
        return Err(AirError::Metallib(
            "MTLB bitcode section bounds invalid".to_string(),
        ));
    }

    let fn_off_u = usize::try_from(fn_off)
        .map_err(|_| AirError::Metallib("function list offset overflow".to_string()))?;
    let fn_sz_u = usize::try_from(fn_sz)
        .map_err(|_| AirError::Metallib("function list size overflow".to_string()))?;
    let pub_off_u = usize::try_from(pub_off)
        .map_err(|_| AirError::Metallib("public metadata offset overflow".to_string()))?;
    let pub_sz_u = usize::try_from(pub_sz)
        .map_err(|_| AirError::Metallib("public metadata size overflow".to_string()))?;
    let priv_off_u = usize::try_from(priv_off)
        .map_err(|_| AirError::Metallib("private metadata offset overflow".to_string()))?;
    let priv_sz_u = usize::try_from(priv_sz)
        .map_err(|_| AirError::Metallib("private metadata size overflow".to_string()))?;
    let bc_off_u = usize::try_from(bc_off)
        .map_err(|_| AirError::Metallib("bitcode offset overflow".to_string()))?;

    let fn_count = read_le32(slice, fn_off_u)? as usize;
    if fn_count > METALLIB_MAX_FUNCS {
        return Err(AirError::Metallib(
            "MTLB function count exceeds limit".to_string(),
        ));
    }

    // Parse optional extended header tags located right after the function list
    // (before the first metadata or bitcode section), e.g. `RLST` and `UUID`.
    let fn_end = fn_off_u + 4 + fn_sz_u;
    let next_sec_off = [
        (pub_sz > 0).then_some(pub_off_u),
        (priv_sz > 0).then_some(priv_off_u),
        Some(bc_off_u),
    ]
    .into_iter()
    .flatten()
    .filter(|&o| o >= fn_end)
    .min()
    .unwrap_or(fn_end);

    let mut src_rlst: Option<(usize, usize)> = None;
    let mut preserved_ext_tags: Vec<([u8; 4], &[u8])> = Vec::new();
    if next_sec_off > fn_end {
        let ext = &slice[fn_end..next_sec_off];
        let mut ep = 0usize;
        while ep.saturating_add(4) <= ext.len() {
            let tag = [ext[ep], ext[ep + 1], ext[ep + 2], ext[ep + 3]];
            ep += 4;
            if &tag == b"ENDT" {
                break;
            }
            if ext.len() - ep < 2 {
                break;
            }
            let tlen = read_le16(ext, ep)? as usize;
            ep += 2;
            if tlen > ext.len() - ep {
                break;
            }
            let val = &ext[ep..ep + tlen];
            ep += tlen;
            match &tag {
                b"RLST" if val.len() == MTLB_RLST_LEN => {
                    let roff = read_le64(val, 0)?;
                    let rlen = read_le64(val, 8)?;
                    if roff <= declared_sz && rlen <= declared_sz - roff && rlen >= 4 {
                        src_rlst = Some((roff as usize, rlen as usize));
                    }
                }
                b"UUID" => {
                    preserved_ext_tags.push((tag, val));
                }
                _ => {}
            }
        }
    }

    struct RawEntry<'a> {
        name: &'a str,
        fn_type: u8,
        pub_rel: u64,
        priv_rel: u64,
        bc_rel: u64,
        mdsz: Option<u64>,
        rflt_rel: Option<u64>,
        tags: Vec<([u8; 4], &'a [u8])>,
    }

    let fn_entries = &slice[fn_off_u + 4..fn_off_u + 4 + fn_sz_u];
    let mut parsed_entries: Vec<RawEntry<'_>> = Vec::with_capacity(fn_count.min(MTLB_INIT_CAP));
    let mut all_bc_offsets: Vec<u64> = Vec::with_capacity(fn_count.min(MTLB_INIT_CAP));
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

        let mut name_opt: Option<&str> = None;
        let mut fn_type_opt: Option<u8> = None;
        let mut offt_opt: Option<(u64, u64, u64)> = None;
        let mut mdsz_opt: Option<u64> = None;
        let mut rflt_opt: Option<u64> = None;
        let mut tags: Vec<([u8; 4], &[u8])> = Vec::new();

        while cur.saturating_add(4) <= entry_end {
            let tag = [
                fn_entries[cur],
                fn_entries[cur + 1],
                fn_entries[cur + 2],
                fn_entries[cur + 3],
            ];
            cur += 4;
            if &tag == b"ENDT" {
                break;
            }
            if entry_end - cur < 2 {
                return Err(AirError::Metallib("MTLB tag length truncated".to_string()));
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

            match &tag {
                b"NAME" => {
                    let mut nlen = val.len();
                    while nlen > 0 && val[nlen - 1] == 0 {
                        nlen -= 1;
                    }
                    if nlen == 0 || nlen > METALLIB_MAX_NAME_LEN || val[..nlen].contains(&0) {
                        return Err(AirError::Metallib("MTLB function name invalid".to_string()));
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
                    if val.len() != MTLB_OFFT_LEN {
                        return Err(AirError::Metallib("MTLB OFFT tag size invalid".to_string()));
                    }
                    offt_opt = Some((
                        read_le64(val, 0)?,
                        read_le64(val, 8)?,
                        read_le64(val, MTLB_OFFT_BC_OFF)?,
                    ));
                }
                b"MDSZ" => {
                    if val.len() != MTLB_MDSZ_LEN {
                        return Err(AirError::Metallib("MTLB MDSZ tag size invalid".to_string()));
                    }
                    mdsz_opt = Some(read_le64(val, 0)?);
                }
                b"RFLT" => {
                    if val.len() != MTLB_MDSZ_LEN {
                        return Err(AirError::Metallib("MTLB RFLT tag size invalid".to_string()));
                    }
                    rflt_opt = Some(read_le64(val, 0)?);
                }
                _ => {}
            }
            tags.push((tag, val));
        }

        pos = entry_end;
        let name =
            name_opt.ok_or_else(|| AirError::Metallib("MTLB entry missing NAME tag".to_string()))?;
        let fn_type = fn_type_opt
            .ok_or_else(|| AirError::Metallib("MTLB entry missing TYPE tag".to_string()))?;
        let (pub_rel, priv_rel, bc_rel) =
            offt_opt.ok_or_else(|| AirError::Metallib("MTLB entry missing OFFT tag".to_string()))?;
        all_bc_offsets.push(bc_rel);
        parsed_entries.push(RawEntry {
            name,
            fn_type,
            pub_rel,
            priv_rel,
            bc_rel,
            mdsz: mdsz_opt,
            rflt_rel: rflt_opt,
            tags,
        });
    }

    all_bc_offsets.sort_unstable();
    all_bc_offsets.dedup();

    let exact_set: BTreeSet<&str> = spec.exact_names.iter().map(|s| s.as_str()).collect();
    let mut found_exact: BTreeSet<&str> = BTreeSet::new();
    let mut selected_indices: Vec<usize> = Vec::new();

    for (idx, e) in parsed_entries.iter().enumerate() {
        if spec.compute_only && e.fn_type != METALLIB_FN_COMPUTE {
            continue;
        }
        let is_exact = exact_set.contains(e.name);
        if is_exact {
            found_exact.insert(e.name);
        }
        let is_pat = !is_exact
            && spec
                .patterns
                .iter()
                .any(|p| match_subset_pattern(e.name, p));
        if is_exact || is_pat {
            selected_indices.push(idx);
        }
    }

    let missing_exact: Vec<String> = spec
        .exact_names
        .iter()
        .filter(|n| !found_exact.contains(n.as_str()))
        .cloned()
        .collect();

    if selected_indices.is_empty() {
        return Err(AirError::Metallib(
            "no matching functions found in metallib".to_string(),
        ));
    }

    let keep_rlst = !spec.strip_reflection
        && src_rlst.is_some()
        && selected_indices
            .iter()
            .any(|&idx| parsed_entries[idx].rflt_rel.is_some());

    let mut out_fn_entries: Vec<u8> = Vec::new();
    let mut out_pub: Vec<u8> = Vec::new();
    let mut out_priv: Vec<u8> = Vec::new();
    let mut out_bc: Vec<u8> = Vec::new();
    let mut out_rlst: Vec<u8> = if keep_rlst { vec![0u8; 4] } else { Vec::new() };
    let mut out_rflt_count: u32 = 0;

    let mut bc_dedup: BTreeMap<(u64, u64), u64> = BTreeMap::new();
    let mut matched_functions: Vec<String> = Vec::with_capacity(selected_indices.len());

    for &idx in &selected_indices {
        let entry = &parsed_entries[idx];
        matched_functions.push(entry.name.to_string());

        // Copy public metadata entry if source has a public metadata section.
        let new_pub_rel = if pub_sz_u > 0 {
            let rel = usize::try_from(entry.pub_rel)
                .map_err(|_| AirError::Metallib("public metadata offset overflow".to_string()))?;
            if rel.saturating_add(4) > pub_sz_u {
                return Err(AirError::Metallib(
                    "MTLB public metadata entry offset out of bounds".to_string(),
                ));
            }
            let esz = read_le32(slice, pub_off_u + rel)? as usize;
            if esz < 4 || esz > pub_sz_u - rel {
                return Err(AirError::Metallib(
                    "MTLB public metadata entry size out of bounds".to_string(),
                ));
            }
            let new_off = out_pub.len() as u64;
            out_pub.extend_from_slice(&slice[pub_off_u + rel..pub_off_u + rel + esz]);
            new_off
        } else {
            0
        };

        // Copy private metadata entry if source has a private metadata section.
        let new_priv_rel = if priv_sz_u > 0 {
            let rel = usize::try_from(entry.priv_rel)
                .map_err(|_| AirError::Metallib("private metadata offset overflow".to_string()))?;
            if rel.saturating_add(4) > priv_sz_u {
                return Err(AirError::Metallib(
                    "MTLB private metadata entry offset out of bounds".to_string(),
                ));
            }
            let esz = read_le32(slice, priv_off_u + rel)? as usize;
            if esz < 4 || esz > priv_sz_u - rel {
                return Err(AirError::Metallib(
                    "MTLB private metadata entry size out of bounds".to_string(),
                ));
            }
            let new_off = out_priv.len() as u64;
            out_priv.extend_from_slice(&slice[priv_off_u + rel..priv_off_u + rel + esz]);
            new_off
        } else {
            0
        };

        // Copy raw bitcode slice (preserving any 0x0B17C0DE wrapper so HASH stays valid).
        if entry.bc_rel > bc_sz {
            return Err(AirError::Metallib(
                "MTLB bitcode offset out of range".to_string(),
            ));
        }
        let raw_bc_len = match entry.mdsz {
            Some(sz) => sz,
            None => {
                let next_off = all_bc_offsets
                    .partition_point(|&o| o <= entry.bc_rel)
                    .checked_sub(0)
                    .and_then(|i| all_bc_offsets.get(i).copied())
                    .unwrap_or(bc_sz);
                next_off.saturating_sub(entry.bc_rel)
            }
        };
        if raw_bc_len == 0
            || raw_bc_len > bc_sz - entry.bc_rel
            || raw_bc_len > METALLIB_MAX_BITCODE_BYTES as u64
        {
            return Err(AirError::Metallib(
                "MTLB bitcode slice length out of range".to_string(),
            ));
        }
        let new_bc_rel = if let Some(&existing) = bc_dedup.get(&(entry.bc_rel, raw_bc_len)) {
            existing
        } else {
            let start = bc_off_u
                .checked_add(usize::try_from(entry.bc_rel).map_err(|_| {
                    AirError::Metallib("MTLB bitcode offset overflow".to_string())
                })?)
                .ok_or_else(|| AirError::Metallib("MTLB bitcode start overflow".to_string()))?;
            let len = usize::try_from(raw_bc_len)
                .map_err(|_| AirError::Metallib("MTLB bitcode len overflow".to_string()))?;
            let raw_slice = slice
                .get(start..start + len)
                .ok_or_else(|| AirError::Metallib("MTLB bitcode slice OOB".to_string()))?;
            let _ = unwrap_bitcode_slice(raw_slice)?;
            let new_off = out_bc.len() as u64;
            out_bc.extend_from_slice(raw_slice);
            bc_dedup.insert((entry.bc_rel, raw_bc_len), new_off);
            new_off
        };

        // Copy optional reflection entry if keeping reflection.
        let new_rflt_rel = if keep_rlst {
            if let (Some((rlst_off, rlst_len)), Some(old_rflt_rel)) = (src_rlst, entry.rflt_rel) {
                let rel = usize::try_from(old_rflt_rel)
                    .map_err(|_| AirError::Metallib("reflection offset overflow".to_string()))?;
                if rel.saturating_add(4) > rlst_len {
                    return Err(AirError::Metallib(
                        "MTLB reflection entry offset out of bounds".to_string(),
                    ));
                }
                let rsz = read_le32(slice, rlst_off + rel)? as usize;
                if rsz < 4 || rsz > rlst_len - rel {
                    return Err(AirError::Metallib(
                        "MTLB reflection entry size out of bounds".to_string(),
                    ));
                }
                let new_off = out_rlst.len() as u64;
                out_rlst.extend_from_slice(&slice[rlst_off + rel..rlst_off + rel + rsz]);
                out_rflt_count = out_rflt_count.saturating_add(1);
                Some(new_off)
            } else {
                None
            }
        } else {
            None
        };

        // Re-serialize function list entry preserving all original tags in order.
        let mut body = Vec::with_capacity(160);
        for &(tag, val) in &entry.tags {
            match &tag {
                b"OFFT" => {
                    body.extend_from_slice(b"OFFT");
                    body.extend_from_slice(&24u16.to_le_bytes());
                    body.extend_from_slice(&new_pub_rel.to_le_bytes());
                    body.extend_from_slice(&new_priv_rel.to_le_bytes());
                    body.extend_from_slice(&new_bc_rel.to_le_bytes());
                }
                b"RFLT" => {
                    if let Some(nr) = new_rflt_rel {
                        body.extend_from_slice(b"RFLT");
                        body.extend_from_slice(&8u16.to_le_bytes());
                        body.extend_from_slice(&nr.to_le_bytes());
                    }
                }
                _ => {
                    body.extend_from_slice(&tag);
                    body.extend_from_slice(&(val.len() as u16).to_le_bytes());
                    body.extend_from_slice(val);
                }
            }
        }
        body.extend_from_slice(b"ENDT");
        let entry_sz = u32::try_from(4 + body.len())
            .map_err(|_| AirError::Metallib("output function entry size overflow".to_string()))?;
        out_fn_entries.extend_from_slice(&entry_sz.to_le_bytes());
        out_fn_entries.extend_from_slice(&body);
    }

    if keep_rlst {
        out_rlst[0..4].copy_from_slice(&out_rflt_count.to_le_bytes());
    }

    let has_ext = keep_rlst || !preserved_ext_tags.is_empty();
    let out_ext_len: usize = if has_ext {
        let rlst_tag_sz = if keep_rlst { 4 + 2 + 16 } else { 0 };
        let other_sz: usize = preserved_ext_tags.iter().map(|(_, v)| 4 + 2 + v.len()).sum();
        rlst_tag_sz + other_sz + 4
    } else {
        0
    };

    let out_fn_off = MTLB_HEADER_SIZE as u64;
    let out_fn_sz = out_fn_entries.len() as u64;
    let cursor = out_fn_off + 4 + out_fn_sz + (out_ext_len as u64);
    let out_pub_off = if out_pub.is_empty() && !has_ext {
        0
    } else {
        cursor
    };
    let out_pub_sz = out_pub.len() as u64;
    let cursor_after_pub = cursor + out_pub_sz;
    let out_priv_off = if out_priv.is_empty() && !has_ext {
        0
    } else {
        cursor_after_pub
    };
    let out_priv_sz = out_priv.len() as u64;
    let out_bc_off = cursor_after_pub + out_priv_sz;
    let out_bc_sz = out_bc.len() as u64;
    let out_rlst_off = out_bc_off + out_bc_sz;
    let out_rlst_sz = out_rlst.len() as u64;
    let total_sz = out_rlst_off + out_rlst_sz;

    let mut out_ext = Vec::with_capacity(out_ext_len);
    if has_ext {
        if keep_rlst {
            out_ext.extend_from_slice(b"RLST");
            out_ext.extend_from_slice(&16u16.to_le_bytes());
            out_ext.extend_from_slice(&out_rlst_off.to_le_bytes());
            out_ext.extend_from_slice(&out_rlst_sz.to_le_bytes());
        }
        for &(tag, val) in &preserved_ext_tags {
            out_ext.extend_from_slice(&tag);
            out_ext.extend_from_slice(&(val.len() as u16).to_le_bytes());
            out_ext.extend_from_slice(val);
        }
        out_ext.extend_from_slice(b"ENDT");
    }
    debug_assert_eq!(out_ext.len(), out_ext_len);

    let mut out = Vec::with_capacity(total_sz as usize);
    out.extend_from_slice(&slice[0..16]);
    out.extend_from_slice(&total_sz.to_le_bytes());
    out.extend_from_slice(&out_fn_off.to_le_bytes());
    out.extend_from_slice(&out_fn_sz.to_le_bytes());
    out.extend_from_slice(&out_pub_off.to_le_bytes());
    out.extend_from_slice(&out_pub_sz.to_le_bytes());
    out.extend_from_slice(&out_priv_off.to_le_bytes());
    out.extend_from_slice(&out_priv_sz.to_le_bytes());
    out.extend_from_slice(&out_bc_off.to_le_bytes());
    out.extend_from_slice(&out_bc_sz.to_le_bytes());
    debug_assert_eq!(out.len(), MTLB_HEADER_SIZE);

    out.extend_from_slice(&(selected_indices.len() as u32).to_le_bytes());
    out.extend_from_slice(&out_fn_entries);
    out.extend_from_slice(&out_ext);
    out.extend_from_slice(&out_pub);
    out.extend_from_slice(&out_priv);
    out.extend_from_slice(&out_bc);
    out.extend_from_slice(&out_rlst);
    debug_assert_eq!(out.len(), total_sz as usize);

    let report = SubsetReport {
        total_input_functions: fn_count,
        matched_functions,
        missing_exact,
        input_bytes: data.len(),
        output_bytes: out.len(),
    };
    Ok((out, report))
}

/// Match a kernel name against a prefix or wildcard pattern (`*` matches any
/// sequence of characters, `?` matches any single character). Patterns with no
/// wildcard characters match as a prefix (`name.starts_with(pattern)`).
pub fn match_subset_pattern(name: &str, pattern: &str) -> bool {
    if !pattern.contains('*') && !pattern.contains('?') {
        return name.starts_with(pattern);
    }
    let n = name.as_bytes();
    let p = pattern.as_bytes();
    let (mut ni, mut pi) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ni = 0usize;
    while ni < n.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == n[ni]) {
            ni += 1;
            pi += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_pi = Some(pi);
            pi += 1;
            star_ni = ni;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ni += 1;
            ni = star_ni;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

/// Human-readable label for a Metal function type code.
pub fn fn_type_name(fn_type: u8) -> &'static str {
    match fn_type {
        METALLIB_FN_VERTEX => "vertex",
        METALLIB_FN_FRAGMENT => "fragment",
        METALLIB_FN_COMPUTE => "compute",
        METALLIB_FN_VISIBLE => "visible",
        METALLIB_FN_INTERSECTION => "intersection",
        _ => "unknown",
    }
}

/// Unwrap either raw LLVM bitcode (`BC\xC0\xDE`) or a Darwin `0x0B17C0DE` bitcode wrapper.
pub fn unwrap_bitcode_slice(raw: &[u8]) -> Result<&[u8], AirError> {
    if raw.len() < RAW_BC_MAGIC.len() || raw.len() > METALLIB_MAX_BITCODE_BYTES {
        return Err(AirError::Metallib("bitcode slice out of bounds".to_string()));
    }
    if is_raw_bitcode_magic(raw) {
        return Ok(raw);
    }
    if raw.len() >= BC_WRAP_HDR_LEN && read_le32(raw, 0)? == BITCODE_WRAPPER_MAGIC {
        let inner_off = read_le32(raw, BC_WRAP_OFF_FIELD)? as usize;
        let inner_sz = read_le32(raw, BC_WRAP_SZ_FIELD)? as usize;
        if inner_off < BC_WRAP_HDR_LEN
            || !(RAW_BC_MAGIC.len()..=METALLIB_MAX_BITCODE_BYTES).contains(&inner_sz)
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
    p.len() >= RAW_BC_MAGIC.len() && p[..RAW_BC_MAGIC.len()] == RAW_BC_MAGIC
}

fn locate_mtlb_slice(data: &[u8]) -> Result<&[u8], AirError> {
    if data.len() >= 4 && &data[..4] == b"MTLB" {
        return Ok(data);
    }
    if data.len() < FAT_HDR_SIZE {
        return Err(AirError::Metallib("metallib data truncated".to_string()));
    }
    let magic_be = read_be32(data, 0)?;
    let is_fat32 =
        magic_be == FAT32_MAGIC_BE || magic_be == FAT32_MAGIC_LE || magic_be == FAT32_METAL_BE;
    let is_fat64 = magic_be == FAT64_MAGIC_BE || magic_be == FAT64_MAGIC_LE;
    if !is_fat32 && !is_fat64 {
        return Err(AirError::Metallib(
            "invalid metallib magic (expected MTLB or Mach-O FAT)".to_string(),
        ));
    }
    let big_endian =
        magic_be == FAT32_MAGIC_BE || magic_be == FAT64_MAGIC_BE || magic_be == FAT32_METAL_BE;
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
    let entry_sz = if is_fat64 {
        FAT64_ENTRY_SIZE
    } else {
        FAT32_ENTRY_SIZE
    };
    if nfat > (data.len() - FAT_HDR_SIZE) / entry_sz {
        return Err(AirError::Metallib(
            "truncated Mach-O FAT table".to_string(),
        ));
    }
    for i in 0..nfat {
        let base = FAT_HDR_SIZE + i * entry_sz;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synth_mtlb(entries: &[(&str, u8, &[u8])], extra_bc_pad: usize) -> Vec<u8> {
        let mut fn_entries = Vec::new();
        let mut bc_section = Vec::new();

        for &(name, fn_type, bc) in entries {
            let bc_rel_off = bc_section.len() as u64;
            bc_section.extend_from_slice(bc);

            let mut entry_body = Vec::new();
            // NAME tag (NUL-terminated)
            entry_body.extend_from_slice(b"NAME");
            entry_body.extend_from_slice(&((name.len() + 1) as u16).to_le_bytes());
            entry_body.extend_from_slice(name.as_bytes());
            entry_body.push(0);
            // TYPE tag
            entry_body.extend_from_slice(b"TYPE");
            entry_body.extend_from_slice(&1u16.to_le_bytes());
            entry_body.push(fn_type);
            // OFFT tag (24 bytes; bitcode relative offset at bytes 16..24)
            entry_body.extend_from_slice(b"OFFT");
            entry_body.extend_from_slice(&24u16.to_le_bytes());
            entry_body.extend_from_slice(&0u64.to_le_bytes());
            entry_body.extend_from_slice(&0u64.to_le_bytes());
            entry_body.extend_from_slice(&bc_rel_off.to_le_bytes());
            // MDSZ tag (8 bytes)
            entry_body.extend_from_slice(b"MDSZ");
            entry_body.extend_from_slice(&8u16.to_le_bytes());
            entry_body.extend_from_slice(&(bc.len() as u64).to_le_bytes());
            // ENDT tag
            entry_body.extend_from_slice(b"ENDT");

            let entry_sz = (4 + entry_body.len()) as u32;
            fn_entries.extend_from_slice(&entry_sz.to_le_bytes());
            fn_entries.extend_from_slice(&entry_body);
        }

        if extra_bc_pad > 0 {
            bc_section.resize(bc_section.len() + extra_bc_pad, 0);
        }

        let fn_off = MTLB_HEADER_SIZE as u64;
        let fn_sz = fn_entries.len() as u64;
        let bc_off = fn_off + 4 + fn_sz;
        let bc_sz = bc_section.len() as u64;
        let declared_sz = bc_off + bc_sz;

        let mut out = Vec::with_capacity(declared_sz as usize);
        out.extend_from_slice(b"MTLB");
        out.extend_from_slice(&[0u8; 12]);
        out.extend_from_slice(&declared_sz.to_le_bytes());
        out.extend_from_slice(&fn_off.to_le_bytes());
        out.extend_from_slice(&fn_sz.to_le_bytes());
        out.extend_from_slice(&[0u8; 32]);
        out.extend_from_slice(&bc_off.to_le_bytes());
        out.extend_from_slice(&bc_sz.to_le_bytes());
        assert_eq!(out.len(), MTLB_HEADER_SIZE);

        out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        out.extend_from_slice(&fn_entries);
        out.extend_from_slice(&bc_section);
        assert_eq!(out.len(), declared_sz as usize);
        out
    }

    #[test]
    fn parse_accepts_metallib_larger_than_32_mib() {
        let bc = [0x42u8, 0x43, 0xC0, 0xDE, 0x01, 0x02, 0x03, 0x04];
        let pad = 34 * 1024 * 1024;
        let mlib = build_synth_mtlb(&[("large_archive_kernel", METALLIB_FN_COMPUTE, &bc)], pad);
        assert!(mlib.len() > 32 * 1024 * 1024);

        let parsed = MetallibArchive::parse(&mlib).expect("metallib >32 MiB should parse");
        assert_eq!(parsed.functions.len(), 1);
        assert_eq!(parsed.functions[0].name, "large_archive_kernel");
        assert_eq!(parsed.functions[0].fn_type, METALLIB_FN_COMPUTE);
        assert_eq!(parsed.functions[0].bitcode, &bc);
    }

    #[test]
    fn parse_rejects_metallib_exceeding_max_bytes() {
        let oversized = vec![0u8; METALLIB_MAX_BYTES + 1];
        let err = MetallibArchive::parse(&oversized).expect_err("oversized metallib must fail");
        assert!(err.to_string().contains("size out of bounds"));
    }

    #[test]
    fn parse_accepts_long_kernel_names_over_127_chars_and_enforces_limit() {
        let bc = [0x42u8, 0x43, 0xC0, 0xDE, 0xAA, 0xBB, 0xCC, 0xDD];
        let name_200 = format!("steel_gemm_{}", "x".repeat(189));
        assert_eq!(name_200.len(), 200);
        let name_max = "k".repeat(METALLIB_MAX_NAME_LEN);
        let name_too_long = "k".repeat(METALLIB_MAX_NAME_LEN + 1);

        let mlib_ok = build_synth_mtlb(
            &[
                (name_200.as_str(), METALLIB_FN_COMPUTE, &bc),
                (name_max.as_str(), METALLIB_FN_COMPUTE, &bc),
            ],
            0,
        );
        let parsed = MetallibArchive::parse(&mlib_ok).expect("names up to 512 chars should parse");
        assert_eq!(parsed.functions.len(), 2);
        assert_eq!(parsed.functions[0].name, name_200);
        assert_eq!(parsed.functions[1].name, name_max);

        let mlib_bad = build_synth_mtlb(&[(name_too_long.as_str(), METALLIB_FN_COMPUTE, &bc)], 0);
        let err = MetallibArchive::parse(&mlib_bad).expect_err("name over limit must fail");
        assert!(err.to_string().contains("name invalid"));
    }

    #[test]
    fn parse_accepts_more_than_4096_functions_and_enforces_limit() {
        let bc = [0x42u8, 0x43, 0xC0, 0xDE];
        let names: Vec<String> = (0..5000).map(|i| format!("mlx_kernel_{i}")).collect();
        let entries: Vec<(&str, u8, &[u8])> = names
            .iter()
            .map(|n| (n.as_str(), METALLIB_FN_COMPUTE, bc.as_slice()))
            .collect();
        let mlib = build_synth_mtlb(&entries, 0);
        let parsed = MetallibArchive::parse(&mlib).expect("5000 functions should parse");
        assert_eq!(parsed.functions.len(), 5000);
        assert_eq!(parsed.functions[4999].name, "mlx_kernel_4999");

        // Forged header declaring METALLIB_MAX_FUNCS + 1 must be rejected cleanly.
        let mut bad = build_synth_mtlb(&[("k0", METALLIB_FN_COMPUTE, &bc)], 0);
        bad[MTLB_HEADER_SIZE..MTLB_HEADER_SIZE + 4]
            .copy_from_slice(&((METALLIB_MAX_FUNCS + 1) as u32).to_le_bytes());
        let err = MetallibArchive::parse(&bad).expect_err("function count over limit must fail");
        assert!(err.to_string().contains("function count exceeds limit"));
    }

    #[test]
    fn subset_extractor_preserves_selected_kernels_and_deduplicates_bitcode() {
        let bc_a = [0x42u8, 0x43, 0xC0, 0xDE, 0x11, 0x22, 0x33, 0x44];
        let bc_b = [0x42u8, 0x43, 0xC0, 0xDE, 0x55, 0x66, 0x77, 0x88];
        let bc_c = [0x42u8, 0x43, 0xC0, 0xDE, 0x99, 0xAA, 0xBB, 0xCC];
        let full = build_synth_mtlb(
            &[
                ("copy_f32", METALLIB_FN_COMPUTE, &bc_a),
                ("vv_Addfloat32", METALLIB_FN_COMPUTE, &bc_b),
                ("steel_gemm_f32", METALLIB_FN_COMPUTE, &bc_c),
                ("unused_vert", METALLIB_FN_VERTEX, &bc_a),
            ],
            0,
        );

        let sub = extract_metallib_subset(&full, &["copy_f32", "steel_gemm_f32"])
            .expect("subset extraction should succeed");
        assert!(sub.len() < full.len());
        let parsed = MetallibArchive::parse(&sub).expect("subset should parse");
        assert_eq!(parsed.functions.len(), 2);
        assert_eq!(parsed.functions[0].name, "copy_f32");
        assert_eq!(parsed.functions[0].bitcode, &bc_a);
        assert_eq!(parsed.functions[1].name, "steel_gemm_f32");
        assert_eq!(parsed.functions[1].bitcode, &bc_c);

        // Pattern matching with prefix + wildcard + compute_only.
        let spec = SubsetSpec {
            exact_names: vec!["vv_Addfloat32".to_string()],
            patterns: vec!["*gemm*".to_string(), "copy_".to_string()],
            compute_only: true,
            strip_reflection: false,
        };
        let (sub2, report) = extract_metallib_subset_with_spec(&full, &spec)
            .expect("pattern subset should succeed");
        assert_eq!(report.total_input_functions, 4);
        assert_eq!(
            report.matched_functions,
            vec!["copy_f32", "vv_Addfloat32", "steel_gemm_f32"]
        );
        assert!(report.missing_exact.is_empty());
        let parsed2 = MetallibArchive::parse(&sub2).expect("pattern subset should parse");
        assert_eq!(parsed2.functions.len(), 3);

        // Missing exact name fails cleanly in `extract_metallib_subset`.
        let err = extract_metallib_subset(&full, &["copy_f32", "does_not_exist"])
            .expect_err("missing exact function must error");
        assert!(err.to_string().contains("does_not_exist"));
    }

    #[test]
    fn match_subset_pattern_handles_prefix_and_wildcards() {
        assert!(match_subset_pattern("steel_gemm_fused_nn", "steel_gemm_"));
        assert!(!match_subset_pattern("vv_Addfloat32", "steel_gemm_"));
        assert!(match_subset_pattern("block_softmax_float32", "*softmax*"));
        assert!(match_subset_pattern("v_Sinfloat32", "v_???float32"));
        assert!(!match_subset_pattern("v_Sinhfloat32", "v_???float32"));
    }
}
