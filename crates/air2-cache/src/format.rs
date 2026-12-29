// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Self-verifying binary envelope serialization for compiled shader bytecode and reflection metadata.

use air2_core::{
    AIRN_MAGIC, TARGET_AIRN, TARGET_GLSL, TARGET_SPIRV, TARGET_SPIRV_BDA, TARGET_WGSL,
};

use crate::key::{CacheKey, AIR2_CACHE_SCHEMA_VERSION};
use crate::sha256::Sha256;

/// Four-byte envelope magic (`"A2CC"`).
pub const ENVELOPE_MAGIC: [u8; 4] = *b"A2CC";
/// Fixed envelope header byte length.
pub const ENVELOPE_HEADER_LEN: usize = 88;
/// Default per-entry hard size cap (32 MiB).
pub const DEFAULT_MAX_ENTRY_BYTES: u32 = 32 * 1024 * 1024;
/// Absolute hard ceiling for a single cache file (64 MiB).
pub const HARD_MAX_ENTRY_BYTES: u32 = 64 * 1024 * 1024;
/// Maximum UTF-8 byte length of a cached entry point name.
pub const MAX_ENTRY_POINT_BYTES: usize = 4096;
/// Maximum number of dynamic `[[threadgroup(slot)]]` descriptors per shader.
pub const MAX_CACHED_TG_SLOTS: usize = 32;

const SPIRV_MAGIC_LE: u32 = 0x0723_0203;
const GFX_INFO_SERIALIZED_LEN: usize = 60;
const TG_SLOT_SERIALIZED_LEN: usize = 20;

/// Serialized stage, graphics, and resource reflection metadata matching `air2_graphics_info_t`.
///
/// Intentionally does not implement `Default` so producers cannot silently omit
/// reflection fields behind `..Default::default()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CachedGraphicsInfo {
    pub fn_type: u8,
    pub bind_group: u32,
    pub texture_mask: u32,
    pub sampler_mask: u32,
    pub vertex_input_mask: u32,
    pub color_output_mask: u32,
    pub varying_count: u32,
    pub writes_depth: bool,
    pub early_fragment_tests: bool,
    pub writes_stencil: bool,
    pub uses_layer: bool,
    pub immediate_slot: u32,
    pub immediate_size: u32,
    pub accel_struct_mask: u32,
    pub color_input_mask: u32,
    pub num_tg_slots: u32,
    pub tg_slot_mask: u32,
    pub push_ssbo_mask: u32,
    pub shader_flags: u32,
}

/// Serialized dynamic `[[threadgroup(slot)]]` reflection descriptor matching `air2_tg_slot_info_t`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CachedTgSlot {
    pub slot: u32,
    pub elem_size: u32,
    pub elem_align: u32,
    pub alloc_bytes: u32,
    pub atomic: bool,
}

/// Complete cached shader compilation artifact (compiled bytecode + full reflection metadata).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedArtifact {
    pub target_format: u32,
    pub binding_mask: u32,
    pub readonly_mask: u32,
    pub workgroup_size: [u32; 3],
    pub entry_point: String,
    pub bytecode: Vec<u8>,
    pub graphics_info: Option<CachedGraphicsInfo>,
    pub tg_slots: Vec<CachedTgSlot>,
}

/// Reason an envelope failed encoding or strict decode validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormatError {
    InvalidArtifact(&'static str),
    Oversize,
    Truncated,
    BadMagic,
    VersionMismatch { got: u32, expected: u32 },
    UnsupportedFlags(u32),
    KeyMismatch,
    ChecksumMismatch,
    MalformedPayload(&'static str),
}

impl std::fmt::Display for FormatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidArtifact(msg) => write!(f, "invalid cache artifact: {msg}"),
            Self::Oversize => f.write_str("cache entry exceeds size limit"),
            Self::Truncated => f.write_str("cache entry is truncated"),
            Self::BadMagic => f.write_str("cache entry has invalid magic"),
            Self::VersionMismatch { got, expected } => {
                write!(f, "cache schema version mismatch: got {got}, expected {expected}")
            }
            Self::UnsupportedFlags(flags) => write!(f, "unsupported cache envelope flags 0x{flags:x}"),
            Self::KeyMismatch => f.write_str("cache entry key digest mismatch"),
            Self::ChecksumMismatch => f.write_str("cache entry SHA-256 integrity check failed"),
            Self::MalformedPayload(msg) => write!(f, "malformed cache payload: {msg}"),
        }
    }
}

impl std::error::Error for FormatError {}

/// Validate artifact invariants before storing or after decoding from disk.
pub fn validate_artifact(art: &CachedArtifact) -> Result<(), FormatError> {
    if art.target_format == 0 {
        return Err(FormatError::InvalidArtifact("target_format is zero"));
    }
    if art.entry_point.is_empty()
        || art.entry_point.len() > MAX_ENTRY_POINT_BYTES
        || art.entry_point.as_bytes().contains(&0)
    {
        return Err(FormatError::InvalidArtifact("entry_point is empty, too long, or contains NUL"));
    }
    if art.tg_slots.len() > MAX_CACHED_TG_SLOTS {
        return Err(FormatError::InvalidArtifact("tg_slots count exceeds limit"));
    }
    let mut seen_tg_mask = 0u32;
    for s in &art.tg_slots {
        if s.slot as usize >= MAX_CACHED_TG_SLOTS {
            return Err(FormatError::InvalidArtifact("tg_slot index exceeds limit"));
        }
        let bit = 1u32 << s.slot;
        if (seen_tg_mask & bit) != 0 {
            return Err(FormatError::InvalidArtifact("duplicate tg_slot index"));
        }
        seen_tg_mask |= bit;
        if s.elem_align != 0 && !s.elem_align.is_power_of_two() {
            return Err(FormatError::InvalidArtifact("tg_slot elem_align is not power of two"));
        }
    }
    if let Some(g) = &art.graphics_info {
        if g.num_tg_slots as usize != art.tg_slots.len() {
            return Err(FormatError::InvalidArtifact(
                "graphics_info.num_tg_slots disagrees with tg_slots length",
            ));
        }
        if !art.tg_slots.is_empty() && g.tg_slot_mask != seen_tg_mask {
            return Err(FormatError::InvalidArtifact(
                "graphics_info.tg_slot_mask disagrees with tg_slots entries",
            ));
        }
        let is_builtin_target = matches!(
            art.target_format,
            TARGET_SPIRV | TARGET_SPIRV_BDA | TARGET_WGSL | TARGET_GLSL | TARGET_AIRN
        );
        if is_builtin_target && g.fn_type > 2 {
            return Err(FormatError::InvalidArtifact("invalid built-in shader stage fn_type"));
        }
        if g.immediate_size != 0
            && (g.immediate_size < 4
                || g.immediate_size > air2_core::MAX_IMMEDIATE_BYTES
                || (g.immediate_size & 3) != 0
                || g.immediate_slot >= 32
                || (art.binding_mask & (1u32 << g.immediate_slot)) != 0)
        {
            return Err(FormatError::InvalidArtifact(
                "invalid immediate push-constant reflection metadata",
            ));
        }
    }
    if art.bytecode.is_empty() {
        return Err(FormatError::InvalidArtifact("bytecode is empty"));
    }
    match art.target_format {
        TARGET_SPIRV | TARGET_SPIRV_BDA => {
            if art.bytecode.len() < 20 || (art.bytecode.len() & 3) != 0 {
                return Err(FormatError::InvalidArtifact("SPIR-V bytecode size or alignment invalid"));
            }
            let magic = u32::from_le_bytes([
                art.bytecode[0],
                art.bytecode[1],
                art.bytecode[2],
                art.bytecode[3],
            ]);
            if magic != SPIRV_MAGIC_LE {
                return Err(FormatError::InvalidArtifact("SPIR-V magic word mismatch"));
            }
        }
        TARGET_AIRN => {
            if art.bytecode.len() < 64 || (art.bytecode.len() & 3) != 0 {
                return Err(FormatError::InvalidArtifact("AIRN bytecode size or alignment invalid"));
            }
            let magic = u32::from_le_bytes([
                art.bytecode[0],
                art.bytecode[1],
                art.bytecode[2],
                art.bytecode[3],
            ]);
            if magic != AIRN_MAGIC {
                return Err(FormatError::InvalidArtifact("AIRN magic word mismatch"));
            }
        }
        TARGET_WGSL | TARGET_GLSL => {
            if std::str::from_utf8(&art.bytecode).is_err() {
                return Err(FormatError::InvalidArtifact("WGSL/GLSL payload is not valid UTF-8"));
            }
        }
        _ => {}
    }
    Ok(())
}

/// Encode a validated [`CachedArtifact`] into a self-verifying `"A2CC"` binary envelope.
pub fn encode_envelope(
    key: &CacheKey,
    art: &CachedArtifact,
    max_file_bytes: usize,
) -> Result<Vec<u8>, FormatError> {
    validate_artifact(art)?;
    let max_cap = max_file_bytes.min(HARD_MAX_ENTRY_BYTES as usize);
    if max_cap <= ENVELOPE_HEADER_LEN {
        return Err(FormatError::Oversize);
    }

    let entry_bytes = art.entry_point.as_bytes();
    let gfx_len = if art.graphics_info.is_some() {
        GFX_INFO_SERIALIZED_LEN
    } else {
        0
    };
    let tg_len = art
        .tg_slots
        .len()
        .checked_mul(TG_SLOT_SERIALIZED_LEN)
        .ok_or(FormatError::Oversize)?;
    let payload_len = 24usize
        .checked_add(4)
        .and_then(|v| v.checked_add(entry_bytes.len()))
        .and_then(|v| v.checked_add(4))
        .and_then(|v| v.checked_add(gfx_len))
        .and_then(|v| v.checked_add(4))
        .and_then(|v| v.checked_add(tg_len))
        .and_then(|v| v.checked_add(4))
        .and_then(|v| v.checked_add(art.bytecode.len()))
        .ok_or(FormatError::Oversize)?;

    let total_len = ENVELOPE_HEADER_LEN
        .checked_add(payload_len)
        .ok_or(FormatError::Oversize)?;
    if total_len > max_cap {
        return Err(FormatError::Oversize);
    }

    let mut out = Vec::with_capacity(total_len);
    // Reserve header prefix [0..56] + digest placeholder [56..88].
    out.extend_from_slice(&ENVELOPE_MAGIC);
    out.extend_from_slice(&AIR2_CACHE_SCHEMA_VERSION.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // flags
    out.extend_from_slice(&(ENVELOPE_HEADER_LEN as u32).to_le_bytes());
    out.extend_from_slice(key.as_bytes());
    out.extend_from_slice(&(payload_len as u64).to_le_bytes());
    out.extend_from_slice(&[0u8; 32]); // envelope_sha256 placeholder
    debug_assert_eq!(out.len(), ENVELOPE_HEADER_LEN);

    // Payload.
    out.extend_from_slice(&art.target_format.to_le_bytes());
    out.extend_from_slice(&art.binding_mask.to_le_bytes());
    out.extend_from_slice(&art.readonly_mask.to_le_bytes());
    out.extend_from_slice(&art.workgroup_size[0].to_le_bytes());
    out.extend_from_slice(&art.workgroup_size[1].to_le_bytes());
    out.extend_from_slice(&art.workgroup_size[2].to_le_bytes());
    out.extend_from_slice(&(entry_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(entry_bytes);

    match &art.graphics_info {
        Some(g) => {
            out.extend_from_slice(&[1u8, 0, 0, 0]);
            let mut bflags = 0u8;
            if g.writes_depth {
                bflags |= 1 << 0;
            }
            if g.early_fragment_tests {
                bflags |= 1 << 1;
            }
            if g.writes_stencil {
                bflags |= 1 << 2;
            }
            if g.uses_layer {
                bflags |= 1 << 3;
            }
            let gfx_start = out.len();
            out.push(g.fn_type);
            out.push(bflags);
            out.extend_from_slice(&[0u8; 2]);
            out.extend_from_slice(&g.bind_group.to_le_bytes());
            out.extend_from_slice(&g.texture_mask.to_le_bytes());
            out.extend_from_slice(&g.sampler_mask.to_le_bytes());
            out.extend_from_slice(&g.vertex_input_mask.to_le_bytes());
            out.extend_from_slice(&g.color_output_mask.to_le_bytes());
            out.extend_from_slice(&g.varying_count.to_le_bytes());
            out.extend_from_slice(&g.immediate_slot.to_le_bytes());
            out.extend_from_slice(&g.immediate_size.to_le_bytes());
            out.extend_from_slice(&g.accel_struct_mask.to_le_bytes());
            out.extend_from_slice(&g.color_input_mask.to_le_bytes());
            out.extend_from_slice(&g.num_tg_slots.to_le_bytes());
            out.extend_from_slice(&g.tg_slot_mask.to_le_bytes());
            out.extend_from_slice(&g.push_ssbo_mask.to_le_bytes());
            out.extend_from_slice(&g.shader_flags.to_le_bytes());
            debug_assert_eq!(out.len() - gfx_start, GFX_INFO_SERIALIZED_LEN);
        }
        None => {
            out.extend_from_slice(&[0u8; 4]);
        }
    }

    out.extend_from_slice(&(art.tg_slots.len() as u32).to_le_bytes());
    for slot in &art.tg_slots {
        out.extend_from_slice(&slot.slot.to_le_bytes());
        out.extend_from_slice(&slot.elem_size.to_le_bytes());
        out.extend_from_slice(&slot.elem_align.to_le_bytes());
        out.extend_from_slice(&slot.alloc_bytes.to_le_bytes());
        out.push(u8::from(slot.atomic));
        out.extend_from_slice(&[0u8; 3]);
    }

    out.extend_from_slice(&(art.bytecode.len() as u32).to_le_bytes());
    out.extend_from_slice(&art.bytecode);
    debug_assert_eq!(out.len(), total_len);

    // Compute full SHA-256 over header[0..56] || payload[88..total_len].
    let mut h = Sha256::new();
    h.update(&out[0..56]);
    h.update(&out[ENVELOPE_HEADER_LEN..]);
    let digest = h.finalize();
    out[56..88].copy_from_slice(&digest);

    Ok(out)
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], FormatError> {
        let end = self.pos.checked_add(len).ok_or(FormatError::Truncated)?;
        if end > self.buf.len() {
            return Err(FormatError::Truncated);
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, FormatError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, FormatError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

/// Strictly verify and decode an `"A2CC"` envelope against `expected_key` and `max_file_bytes`.
pub fn decode_envelope(
    raw: &[u8],
    expected_key: &CacheKey,
    max_file_bytes: usize,
) -> Result<CachedArtifact, FormatError> {
    let max_cap = max_file_bytes.min(HARD_MAX_ENTRY_BYTES as usize);
    if raw.len() > max_cap {
        return Err(FormatError::Oversize);
    }
    if raw.len() < ENVELOPE_HEADER_LEN {
        return Err(FormatError::Truncated);
    }
    if raw[0..4] != ENVELOPE_MAGIC {
        return Err(FormatError::BadMagic);
    }
    let version = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if version != AIR2_CACHE_SCHEMA_VERSION {
        return Err(FormatError::VersionMismatch {
            got: version,
            expected: AIR2_CACHE_SCHEMA_VERSION,
        });
    }
    let flags = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    if flags != 0 {
        return Err(FormatError::UnsupportedFlags(flags));
    }
    let hdr_len = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
    if hdr_len != ENVELOPE_HEADER_LEN {
        return Err(FormatError::MalformedPayload("header length mismatch"));
    }
    if &raw[16..48] != expected_key.as_bytes() {
        return Err(FormatError::KeyMismatch);
    }
    let payload_len = u64::from_le_bytes([
        raw[48], raw[49], raw[50], raw[51], raw[52], raw[53], raw[54], raw[55],
    ]);
    let actual_payload_len = (raw.len() - ENVELOPE_HEADER_LEN) as u64;
    if payload_len != actual_payload_len {
        return Err(FormatError::Truncated);
    }

    // Verify full 256-bit SHA-256 BEFORE parsing any untrusted payload fields.
    let mut h = Sha256::new();
    h.update(&raw[0..56]);
    h.update(&raw[ENVELOPE_HEADER_LEN..]);
    let calc_digest = h.finalize();
    if calc_digest != raw[56..88] {
        return Err(FormatError::ChecksumMismatch);
    }

    let mut r = Reader::new(&raw[ENVELOPE_HEADER_LEN..]);
    let target_format = r.read_u32()?;
    let binding_mask = r.read_u32()?;
    let readonly_mask = r.read_u32()?;
    let wg0 = r.read_u32()?;
    let wg1 = r.read_u32()?;
    let wg2 = r.read_u32()?;
    let entry_len = r.read_u32()? as usize;
    if entry_len == 0 || entry_len > MAX_ENTRY_POINT_BYTES || entry_len > r.remaining() {
        return Err(FormatError::MalformedPayload("invalid entry point length"));
    }
    let entry_bytes = r.read_bytes(entry_len)?;
    let entry_point = std::str::from_utf8(entry_bytes)
        .map_err(|_| FormatError::MalformedPayload("entry point is not valid UTF-8"))?
        .to_string();

    let has_gfx = r.read_u8()?;
    let gfx_pad = r.read_bytes(3)?;
    if gfx_pad != [0, 0, 0] {
        return Err(FormatError::MalformedPayload("non-zero graphics header padding"));
    }
    let graphics_info = match has_gfx {
        0 => None,
        1 => {
            if r.remaining() < GFX_INFO_SERIALIZED_LEN {
                return Err(FormatError::Truncated);
            }
            let fn_type = r.read_u8()?;
            let bflags = r.read_u8()?;
            if (bflags & !0x0f) != 0 {
                return Err(FormatError::MalformedPayload("unknown graphics boolean flags"));
            }
            let pad = r.read_bytes(2)?;
            if pad != [0, 0] {
                return Err(FormatError::MalformedPayload("non-zero graphics info padding"));
            }
            Some(CachedGraphicsInfo {
                fn_type,
                writes_depth: (bflags & (1 << 0)) != 0,
                early_fragment_tests: (bflags & (1 << 1)) != 0,
                writes_stencil: (bflags & (1 << 2)) != 0,
                uses_layer: (bflags & (1 << 3)) != 0,
                bind_group: r.read_u32()?,
                texture_mask: r.read_u32()?,
                sampler_mask: r.read_u32()?,
                vertex_input_mask: r.read_u32()?,
                color_output_mask: r.read_u32()?,
                varying_count: r.read_u32()?,
                immediate_slot: r.read_u32()?,
                immediate_size: r.read_u32()?,
                accel_struct_mask: r.read_u32()?,
                color_input_mask: r.read_u32()?,
                num_tg_slots: r.read_u32()?,
                tg_slot_mask: r.read_u32()?,
                push_ssbo_mask: r.read_u32()?,
                shader_flags: r.read_u32()?,
            })
        }
        _ => return Err(FormatError::MalformedPayload("invalid has_graphics_info tag")),
    };

    let tg_count = r.read_u32()? as usize;
    if tg_count > MAX_CACHED_TG_SLOTS {
        return Err(FormatError::MalformedPayload("tg_slot_count exceeds maximum"));
    }
    let tg_bytes = tg_count
        .checked_mul(TG_SLOT_SERIALIZED_LEN)
        .ok_or(FormatError::MalformedPayload("tg_slot_count overflow"))?;
    if tg_bytes > r.remaining() {
        return Err(FormatError::Truncated);
    }
    let mut tg_slots = Vec::with_capacity(tg_count);
    for _ in 0..tg_count {
        let slot = r.read_u32()?;
        let elem_size = r.read_u32()?;
        let elem_align = r.read_u32()?;
        let alloc_bytes = r.read_u32()?;
        let atomic_b = r.read_u8()?;
        let pad = r.read_bytes(3)?;
        if atomic_b > 1 || pad != [0, 0, 0] {
            return Err(FormatError::MalformedPayload("invalid tg slot bool or padding"));
        }
        tg_slots.push(CachedTgSlot {
            slot,
            elem_size,
            elem_align,
            alloc_bytes,
            atomic: atomic_b == 1,
        });
    }

    let bytecode_len = r.read_u32()? as usize;
    if bytecode_len == 0 || bytecode_len != r.remaining() {
        return Err(FormatError::MalformedPayload(
            "bytecode length mismatch or trailing bytes",
        ));
    }
    let bytecode = r.read_bytes(bytecode_len)?.to_vec();

    let artifact = CachedArtifact {
        target_format,
        binding_mask,
        readonly_mask,
        workgroup_size: [wg0, wg1, wg2],
        entry_point,
        bytecode,
        graphics_info,
        tg_slots,
    };
    validate_artifact(&artifact)?;
    Ok(artifact)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_spirv_artifact() -> CachedArtifact {
        let mut words = vec![0x0723_0203u32, 0x0001_0600, 0, 16, 0, 0x0002_0011, 1];
        let mut bytecode = Vec::with_capacity(words.len() * 4);
        for w in words.drain(..) {
            bytecode.extend_from_slice(&w.to_le_bytes());
        }
        CachedArtifact {
            target_format: TARGET_SPIRV,
            binding_mask: 0x07,
            readonly_mask: 0x03,
            workgroup_size: [0, 0, 0],
            entry_point: "main".to_string(),
            bytecode,
            graphics_info: Some(CachedGraphicsInfo {
                fn_type: 2,
                bind_group: 0,
                texture_mask: 0x1,
                sampler_mask: 0x2,
                vertex_input_mask: 0,
                color_output_mask: 0,
                varying_count: 0,
                writes_depth: false,
                early_fragment_tests: false,
                writes_stencil: false,
                uses_layer: false,
                immediate_slot: 3,
                immediate_size: 64,
                accel_struct_mask: 0,
                color_input_mask: 0,
                num_tg_slots: 1,
                tg_slot_mask: 0x1,
                push_ssbo_mask: 0x07,
                shader_flags: 0x01,
            }),
            tg_slots: vec![CachedTgSlot {
                slot: 0,
                elem_size: 4,
                elem_align: 4,
                alloc_bytes: 1024,
                atomic: true,
            }],
        }
    }

    #[test]
    fn roundtrip_and_tamper_rejection() {
        let key = CacheKey::from_bytes([0xAB; 32]);
        let art = sample_spirv_artifact();
        let encoded = encode_envelope(&key, &art, DEFAULT_MAX_ENTRY_BYTES as usize).unwrap();
        let decoded = decode_envelope(&encoded, &key, DEFAULT_MAX_ENTRY_BYTES as usize).unwrap();
        assert_eq!(decoded, art);

        // Wrong key.
        let wrong_key = CacheKey::from_bytes([0xCD; 32]);
        assert_eq!(
            decode_envelope(&encoded, &wrong_key, DEFAULT_MAX_ENTRY_BYTES as usize),
            Err(FormatError::KeyMismatch)
        );

        // Corrupted payload bit.
        let mut flipped = encoded.clone();
        *flipped.last_mut().unwrap() ^= 0x01;
        assert_eq!(
            decode_envelope(&flipped, &key, DEFAULT_MAX_ENTRY_BYTES as usize),
            Err(FormatError::ChecksumMismatch)
        );

        // Corrupted magic.
        let mut bad_magic = encoded.clone();
        bad_magic[0] ^= 0xff;
        assert_eq!(
            decode_envelope(&bad_magic, &key, DEFAULT_MAX_ENTRY_BYTES as usize),
            Err(FormatError::BadMagic)
        );

        // Schema version mismatch.
        let mut bad_ver = encoded.clone();
        bad_ver[4] = 99;
        assert_eq!(
            decode_envelope(&bad_ver, &key, DEFAULT_MAX_ENTRY_BYTES as usize),
            Err(FormatError::VersionMismatch {
                got: 99,
                expected: AIR2_CACHE_SCHEMA_VERSION
            })
        );

        // Truncation.
        assert_eq!(
            decode_envelope(
                &encoded[..encoded.len() - 1],
                &key,
                DEFAULT_MAX_ENTRY_BYTES as usize
            ),
            Err(FormatError::Truncated)
        );

        // Trailing garbage.
        let mut extra = encoded.clone();
        extra.push(0);
        assert_eq!(
            decode_envelope(&extra, &key, DEFAULT_MAX_ENTRY_BYTES as usize),
            Err(FormatError::Truncated)
        );

        // Oversize cap.
        assert_eq!(
            decode_envelope(&encoded, &key, encoded.len() - 1),
            Err(FormatError::Oversize)
        );
    }

    #[test]
    fn rejects_invalid_spirv_and_wgsl_artifacts() {
        let key = CacheKey::from_bytes([0x11; 32]);
        let mut bad_spv = sample_spirv_artifact();
        bad_spv.bytecode[0] = 0x00;
        assert!(matches!(
            encode_envelope(&key, &bad_spv, DEFAULT_MAX_ENTRY_BYTES as usize),
            Err(FormatError::InvalidArtifact(_))
        ));

        let bad_wgsl = CachedArtifact {
            target_format: TARGET_WGSL,
            binding_mask: 1,
            readonly_mask: 0,
            workgroup_size: [64, 1, 1],
            entry_point: "main".to_string(),
            bytecode: vec![0xff, 0xfe, 0xfd],
            graphics_info: None,
            tg_slots: Vec::new(),
        };
        assert!(matches!(
            encode_envelope(&key, &bad_wgsl, DEFAULT_MAX_ENTRY_BYTES as usize),
            Err(FormatError::InvalidArtifact(_))
        ));
    }
}
