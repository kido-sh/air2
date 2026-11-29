// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Tier-0 `MTLBinaryArchive` / Mach-O 64 `__TEXT,__text` native shader binary extractor.
//!
//! Bounds-checked, overflow-safe parser for precompiled GPU machine code slices embedded
//! in Apple `MTLBinaryArchive` containers or raw Mach-O 64 objects. When the requested
//! GPU architecture does not match the embedded binary slice, returns
//! [`ArchiveError::ArchMismatch`] so callers cleanly fall through to Tier-1 AIR compilation.

use crate::error::ArchiveError;

/// Mach-O 64-bit little-endian magic (`MH_MAGIC_64`).
pub const MACHO_64_MAGIC: u32 = 0xFEED_FACF;

/// Mach-O `LC_SEGMENT_64` load command identifier.
pub const LC_SEGMENT_64: u32 = 0x19;

/// Mach-O CPU type for Apple GPU native binaries (`CPU_TYPE_APPLEGPU`).
pub const CPU_TYPE_APPLEGPU: u32 = 0x0100_0013;

/// Maximum native `__TEXT,__text` binary payload size accepted (16 MiB).
pub const MAX_NATIVE_TEXT_BYTES: usize = 16 * 1024 * 1024;

/// Size of the Apple G18 `MTLBinaryArchive` NOP preamble stripped before entry.
pub const G18_PREAMBLE_BYTES: usize = 0x40;

const MACHO64_HDR_SIZE: usize = 32;
const SEG64_CMD_SIZE: usize = 72;
const SECT64_SIZE: usize = 80;
const G18_HDR_PREFIX: [u8; 4] = [0xA3, 0x00, 0x01, 0x00];
const G18_HDR_TAIL: [u8; 2] = [0x08, 0x04];
const G18_NOP_PAIR: [u8; 2] = [0x08, 0x00];
const G18_HDR_LEN: usize = 12;

/// Canonical Mach-O `cpusubtype` tags for Apple GPU families.
pub const SUBTYPE_APPLE_G13: u32 = 0x0101;
pub const SUBTYPE_APPLE_G14: u32 = 0x0111;
pub const SUBTYPE_APPLE_G15: u32 = 0x0121;
pub const SUBTYPE_APPLE_G16: u32 = 0x0131;
pub const SUBTYPE_APPLE_G17: u32 = 0x0141;
pub const SUBTYPE_APPLE_G18: u32 = 0x01C3;

/// Target GPU architecture filter for Tier-0 precompiled binary extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GpuArch {
    /// Accept any valid Mach-O 64 `__TEXT,__text` slice regardless of architecture tag.
    Any = 0,
    AppleG13 = 1,
    AppleG14 = 2,
    AppleG15 = 3,
    AppleG16 = 4,
    AppleG17 = 5,
    AppleG18 = 6,
}

impl GpuArch {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Any),
            1 => Some(Self::AppleG13),
            2 => Some(Self::AppleG14),
            3 => Some(Self::AppleG15),
            4 => Some(Self::AppleG16),
            5 => Some(Self::AppleG17),
            6 => Some(Self::AppleG18),
            _ => None,
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "any" => Some(Self::Any),
            "g13" | "apple-g13" | "appleg13" => Some(Self::AppleG13),
            "g14" | "apple-g14" | "appleg14" => Some(Self::AppleG14),
            "g15" | "apple-g15" | "appleg15" => Some(Self::AppleG15),
            "g16" | "apple-g16" | "appleg16" => Some(Self::AppleG16),
            "g17" | "apple-g17" | "appleg17" => Some(Self::AppleG17),
            "g18" | "apple-g18" | "appleg18" => Some(Self::AppleG18),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Any => "any",
            Self::AppleG13 => "g13",
            Self::AppleG14 => "g14",
            Self::AppleG15 => "g15",
            Self::AppleG16 => "g16",
            Self::AppleG17 => "g17",
            Self::AppleG18 => "g18",
        }
    }

    /// Canonical `cpusubtype` emitted in synthetic Mach-O fixtures for this generation.
    pub fn canonical_cpusubtype(self) -> u32 {
        match self {
            Self::Any => 0,
            Self::AppleG13 => SUBTYPE_APPLE_G13,
            Self::AppleG14 => SUBTYPE_APPLE_G14,
            Self::AppleG15 => SUBTYPE_APPLE_G15,
            Self::AppleG16 => SUBTYPE_APPLE_G16,
            Self::AppleG17 => SUBTYPE_APPLE_G17,
            Self::AppleG18 => SUBTYPE_APPLE_G18,
        }
    }

    /// Classify an Apple GPU Mach-O `(cputype, cpusubtype)` pair into a known `GpuArch`.
    pub fn from_macho_header(cputype: u32, cpusubtype: u32) -> Option<Self> {
        if cputype != CPU_TYPE_APPLEGPU {
            return None;
        }
        match cpusubtype {
            0x0100..=0x010F | 13 => Some(Self::AppleG13),
            0x0110..=0x011F | 14 => Some(Self::AppleG14),
            0x0120..=0x012F | 15 => Some(Self::AppleG15),
            0x0130..=0x013F | 16 => Some(Self::AppleG16),
            0x0140..=0x014F | 17 => Some(Self::AppleG17),
            0x01C0..=0x01CF | 0x0150..=0x015F | 18 => Some(Self::AppleG18),
            _ => None,
        }
    }
}

/// Extracted Tier-0 native shader machine code and Mach-O metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedNativeBinary {
    /// Raw native instruction bytes extracted from `__TEXT,__text` (post preamble strip if applicable).
    pub code: Vec<u8>,
    /// Detected GPU architecture if recognized from the Mach-O header.
    pub arch: Option<GpuArch>,
    /// Raw Mach-O 64 `cputype` field.
    pub cputype: u32,
    /// Raw Mach-O 64 `cpusubtype` field.
    pub cpusubtype: u32,
    /// True if the Apple G18 `0x40`-byte NOP preamble was detected and stripped.
    pub preamble_stripped: bool,
    /// Byte offset of the matched Mach-O 64 header within the input archive.
    pub macho_offset: usize,
}

/// Extract a native `__TEXT,__text` machine-code slice from an `MTLBinaryArchive`
/// or Mach-O 64 binary buffer matching `arch_filter`.
///
/// Behavior:
/// - Scans 4-byte-aligned Mach-O 64 headers (`0xfeedfacf`).
/// - Parses `LC_SEGMENT_64` (`0x19`) commands and locates `__text` sections with
///   strict integer overflow checks and a 16 MiB size cap.
/// - Strips the Apple G18 `0x40`-byte empty NOP preamble when present.
/// - Returns [`ArchiveError::ArchMismatch`] if valid native Mach-O `__text` slices exist
///   but none match `arch_filter`, or [`ArchiveError::NotFound`] / [`ArchiveError::Malformed`]
///   otherwise.
pub fn extract_native_binary(
    data: &[u8],
    arch_filter: GpuArch,
) -> Result<ExtractedNativeBinary, ArchiveError> {
    if data.len() < MACHO64_HDR_SIZE {
        return Err(ArchiveError::Malformed(
            "archive buffer shorter than 32-byte Mach-O 64 header".to_string(),
        ));
    }

    let mut mismatch: Option<(u32, u32)> = None;
    let mut saw_macho = false;
    let mut saw_malformed_macho = false;

    let mut i = 0usize;
    while i.saturating_add(MACHO64_HDR_SIZE) <= data.len() {
        let magic = read_le32(data, i);
        if magic != MACHO_64_MAGIC {
            i += 4;
            continue;
        }
        saw_macho = true;

        let cputype = read_le32(data, i + 4);
        let cpusubtype = read_le32(data, i + 8);
        let ncmds = read_le32(data, i + 16);
        let sizeofcmds = read_le32(data, i + 20) as usize;

        let cmds_start = match i.checked_add(MACHO64_HDR_SIZE) {
            Some(v) if v <= data.len() => v,
            _ => {
                saw_malformed_macho = true;
                i += 4;
                continue;
            }
        };
        let cmds_end = match cmds_start.checked_add(sizeofcmds) {
            Some(v) if v <= data.len() => v,
            _ => {
                saw_malformed_macho = true;
                i += 4;
                continue;
            }
        };

        let mut off = cmds_start;
        for _ in 0..ncmds {
            if off.checked_add(8).is_none_or(|e| e > cmds_end) {
                saw_malformed_macho = true;
                break;
            }
            let cmd = read_le32(data, off);
            let csz = read_le32(data, off + 4) as usize;
            if csz < 8 {
                saw_malformed_macho = true;
                break;
            }
            let cmd_end = match off.checked_add(csz) {
                Some(v) if v <= cmds_end => v,
                _ => {
                    saw_malformed_macho = true;
                    break;
                }
            };

            if cmd == LC_SEGMENT_64 && csz >= SEG64_CMD_SIZE {
                let nsects = read_le32(data, off + 64);
                let mut so = off + SEG64_CMD_SIZE;
                for _ in 0..nsects {
                    let sect_end = match so.checked_add(SECT64_SIZE) {
                        Some(v) if v <= cmd_end => v,
                        _ => {
                            saw_malformed_macho = true;
                            break;
                        }
                    };
                    let sect_name = &data[so..so + 16];
                    let seg_name = &data[so + 16..so + 32];
                    if is_text_section(sect_name, seg_name) {
                        let sz_u64 = read_le64(data, so + 40);
                        let foff_u32 = read_le32(data, so + 48);
                        if sz_u64 == 0 || sz_u64 > MAX_NATIVE_TEXT_BYTES as u64 {
                            saw_malformed_macho = true;
                            so = sect_end;
                            continue;
                        }
                        let sz = match usize::try_from(sz_u64) {
                            Ok(v) => v,
                            Err(_) => {
                                saw_malformed_macho = true;
                                so = sect_end;
                                continue;
                            }
                        };
                        let code_start = match i.checked_add(foff_u32 as usize) {
                            Some(v) => v,
                            None => {
                                saw_malformed_macho = true;
                                so = sect_end;
                                continue;
                            }
                        };
                        let code_end = match code_start.checked_add(sz) {
                            Some(v) if v <= data.len() => v,
                            _ => {
                                saw_malformed_macho = true;
                                so = sect_end;
                                continue;
                            }
                        };

                        let detected_arch = GpuArch::from_macho_header(cputype, cpusubtype);
                        let arch_matches = match arch_filter {
                            GpuArch::Any => true,
                            req => detected_arch == Some(req),
                        };
                        if !arch_matches {
                            if mismatch.is_none() {
                                mismatch = Some((cputype, cpusubtype));
                            }
                            so = sect_end;
                            continue;
                        }

                        let raw_code = &data[code_start..code_end];
                        let (trimmed, stripped) = strip_g18_nop_preamble(raw_code);
                        return Ok(ExtractedNativeBinary {
                            code: trimmed.to_vec(),
                            arch: detected_arch,
                            cputype,
                            cpusubtype,
                            preamble_stripped: stripped,
                            macho_offset: i,
                        });
                    }
                    so = sect_end;
                }
            }
            off = cmd_end;
        }
        i += 4;
    }

    if let Some((found_cputype, found_cpusubtype)) = mismatch {
        return Err(ArchiveError::ArchMismatch {
            requested: arch_filter.as_str().to_string(),
            found_cputype,
            found_cpusubtype,
        });
    }
    if saw_macho && saw_malformed_macho {
        return Err(ArchiveError::Malformed(
            "Mach-O 64 header contained truncated or out-of-bounds segment/section".to_string(),
        ));
    }
    Err(ArchiveError::NotFound(
        "no __TEXT,__text native binary section found in archive".to_string(),
    ))
}

fn is_text_section(sect_name: &[u8], seg_name: &[u8]) -> bool {
    let sect_ok = &sect_name[..6] == b"__text" && sect_name[6] == 0;
    let seg_ok = (&seg_name[..6] == b"__TEXT" && seg_name[6] == 0) || seg_name[0] == 0;
    sect_ok && seg_ok
}

/// Strip the Apple G18 `MTLBinaryArchive` 64-byte (`0x40`) NOP preamble when present:
/// 12-byte header (`a3 00 01 00 .. .. .. .. .. .. 08 04`) followed by `08 00` NOP pairs
/// up to offset `0x40`.
fn strip_g18_nop_preamble(code: &[u8]) -> (&[u8], bool) {
    if code.len() > G18_PREAMBLE_BYTES
        && code[..4] == G18_HDR_PREFIX
        && code[10..G18_HDR_LEN] == G18_HDR_TAIL
    {
        let mut only_nops = true;
        let mut k = G18_HDR_LEN;
        while k < G18_PREAMBLE_BYTES {
            if code[k..k + 2] != G18_NOP_PAIR {
                only_nops = false;
                break;
            }
            k += 2;
        }
        if only_nops {
            return (&code[G18_PREAMBLE_BYTES..], true);
        }
    }
    (code, false)
}

#[inline]
fn read_le32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn read_le64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_macho64(
        cputype: u32,
        cpusubtype: u32,
        text_payload: &[u8],
        prefix_pad: usize,
    ) -> Vec<u8> {
        let mut buf = vec![0u8; prefix_pad];
        let seg_cmd_size: u32 = 72 + 80;
        let text_foff: u32 = 32 + seg_cmd_size;

        // Mach-O 64 header (32 bytes)
        buf.extend_from_slice(&MACHO_64_MAGIC.to_le_bytes());
        buf.extend_from_slice(&cputype.to_le_bytes());
        buf.extend_from_slice(&cpusubtype.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes()); // MH_OBJECT
        buf.extend_from_slice(&1u32.to_le_bytes()); // ncmds
        buf.extend_from_slice(&seg_cmd_size.to_le_bytes()); // sizeofcmds
        buf.extend_from_slice(&0u32.to_le_bytes()); // flags
        buf.extend_from_slice(&0u32.to_le_bytes()); // reserved

        // LC_SEGMENT_64 (72 bytes)
        buf.extend_from_slice(&LC_SEGMENT_64.to_le_bytes());
        buf.extend_from_slice(&seg_cmd_size.to_le_bytes());
        let mut segname = [0u8; 16];
        segname[..6].copy_from_slice(b"__TEXT");
        buf.extend_from_slice(&segname);
        buf.extend_from_slice(&0u64.to_le_bytes()); // vmaddr
        buf.extend_from_slice(&(text_payload.len() as u64).to_le_bytes()); // vmsize
        buf.extend_from_slice(&(text_foff as u64).to_le_bytes()); // fileoff
        buf.extend_from_slice(&(text_payload.len() as u64).to_le_bytes()); // filesize
        buf.extend_from_slice(&7u32.to_le_bytes()); // maxprot
        buf.extend_from_slice(&5u32.to_le_bytes()); // initprot
        buf.extend_from_slice(&1u32.to_le_bytes()); // nsects
        buf.extend_from_slice(&0u32.to_le_bytes()); // flags

        // section_64 (80 bytes)
        let mut sectname = [0u8; 16];
        sectname[..6].copy_from_slice(b"__text");
        buf.extend_from_slice(&sectname);
        buf.extend_from_slice(&segname);
        buf.extend_from_slice(&0u64.to_le_bytes()); // addr
        buf.extend_from_slice(&(text_payload.len() as u64).to_le_bytes()); // size
        buf.extend_from_slice(&text_foff.to_le_bytes()); // offset
        buf.extend_from_slice(&4u32.to_le_bytes()); // align
        buf.extend_from_slice(&0u32.to_le_bytes()); // reloff
        buf.extend_from_slice(&0u32.to_le_bytes()); // nreloc
        buf.extend_from_slice(&0u32.to_le_bytes()); // flags
        buf.extend_from_slice(&0u32.to_le_bytes()); // reserved1
        buf.extend_from_slice(&0u32.to_le_bytes()); // reserved2
        buf.extend_from_slice(&0u32.to_le_bytes()); // reserved3

        buf.extend_from_slice(text_payload);
        buf
    }

    #[test]
    fn extract_g18_with_nop_preamble_stripped() {
        let mut payload = vec![0u8; G18_PREAMBLE_BYTES];
        payload[0] = 0xA3;
        payload[1] = 0x00;
        payload[2] = 0x01;
        payload[3] = 0x00;
        payload[4] = 0x10;
        payload[10] = 0x08;
        payload[11] = 0x04;
        for k in (12..G18_PREAMBLE_BYTES).step_by(2) {
            payload[k] = 0x08;
            payload[k + 1] = 0x00;
        }
        let body = [0x00u8, 0xD1, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66];
        payload.extend_from_slice(&body);

        let bin = build_synthetic_macho64(CPU_TYPE_APPLEGPU, SUBTYPE_APPLE_G18, &payload, 64);
        let extracted = extract_native_binary(&bin, GpuArch::AppleG18).expect("extract g18");
        assert!(extracted.preamble_stripped);
        assert_eq!(extracted.arch, Some(GpuArch::AppleG18));
        assert_eq!(extracted.code, body);
        assert_eq!(extracted.macho_offset, 64);
    }

    #[test]
    fn extract_without_preamble_preserves_all_bytes() {
        let body = [0x08u8, 0x04, 0x08, 0x00, 0xDE, 0xAD, 0xBE, 0xEF];
        let bin = build_synthetic_macho64(CPU_TYPE_APPLEGPU, SUBTYPE_APPLE_G18, &body, 0);
        let extracted = extract_native_binary(&bin, GpuArch::Any).expect("extract any");
        assert!(!extracted.preamble_stripped);
        assert_eq!(extracted.arch, Some(GpuArch::AppleG18));
        assert_eq!(extracted.code, body);
    }

    #[test]
    fn arch_mismatch_returns_clean_error_for_tier1_fallthrough() {
        let body = [0x11u8, 0x22, 0x33, 0x44];
        let bin = build_synthetic_macho64(CPU_TYPE_APPLEGPU, SUBTYPE_APPLE_G14, &body, 0);
        let err = extract_native_binary(&bin, GpuArch::AppleG18).unwrap_err();
        assert_eq!(
            err,
            ArchiveError::ArchMismatch {
                requested: "g18".to_string(),
                found_cputype: CPU_TYPE_APPLEGPU,
                found_cpusubtype: SUBTYPE_APPLE_G14,
            }
        );
        // Same binary succeeds when requesting G14 or Any.
        assert!(extract_native_binary(&bin, GpuArch::AppleG14).is_ok());
        assert!(extract_native_binary(&bin, GpuArch::Any).is_ok());
    }

    #[test]
    fn truncated_and_overflow_inputs_are_safely_rejected() {
        // Truncated below 32 bytes
        assert!(matches!(
            extract_native_binary(&[0xCF, 0xFA, 0xED, 0xFE], GpuArch::Any),
            Err(ArchiveError::Malformed(_))
        ));

        // Non-Mach-O buffer
        assert!(matches!(
            extract_native_binary(&[0u8; 64], GpuArch::Any),
            Err(ArchiveError::NotFound(_))
        ));

        // Integer overflow in section size and file offset
        let mut crafted = build_synthetic_macho64(
            CPU_TYPE_APPLEGPU,
            SUBTYPE_APPLE_G18,
            &[1, 2, 3, 4],
            0,
        );
        let sect_off = 32 + 72;
        // Set size = u64::MAX and foff = u32::MAX
        crafted[sect_off + 40..sect_off + 48].copy_from_slice(&u64::MAX.to_le_bytes());
        crafted[sect_off + 48..sect_off + 52].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            extract_native_binary(&crafted, GpuArch::Any),
            Err(ArchiveError::Malformed(_))
        ));

        // Oversized (> 16 MiB) declared section size
        let mut oversized = build_synthetic_macho64(
            CPU_TYPE_APPLEGPU,
            SUBTYPE_APPLE_G18,
            &[1, 2, 3, 4],
            0,
        );
        let huge = (MAX_NATIVE_TEXT_BYTES as u64) + 1;
        oversized[sect_off + 40..sect_off + 48].copy_from_slice(&huge.to_le_bytes());
        assert!(matches!(
            extract_native_binary(&oversized, GpuArch::Any),
            Err(ArchiveError::Malformed(_))
        ));

        // Truncated sizeofcmds
        let mut bad_cmds = build_synthetic_macho64(
            CPU_TYPE_APPLEGPU,
            SUBTYPE_APPLE_G18,
            &[1, 2, 3, 4],
            0,
        );
        bad_cmds[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            extract_native_binary(&bad_cmds, GpuArch::Any),
            Err(ArchiveError::Malformed(_))
        ));
    }
}
