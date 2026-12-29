// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Error types for `air2-core` and downstream compiler crates.

use std::fmt;

use crate::refusal::Air2Refusal;

/// Structured error categories for Tier-0 `MTLBinaryArchive` native extraction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArchiveError {
    /// No Mach-O 64 `__TEXT,__text` native slice was found in the buffer.
    NotFound(String),
    /// A native Mach-O 64 slice was found, but its GPU architecture did not match the requested filter.
    ArchMismatch {
        requested: String,
        found_cputype: u32,
        found_cpusubtype: u32,
    },
    /// Input was truncated, out of bounds, or structurally malformed.
    Malformed(String),
}

impl fmt::Display for ArchiveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(s) => write!(f, "native archive slice not found: {s}"),
            Self::ArchMismatch {
                requested,
                found_cputype,
                found_cpusubtype,
            } => write!(
                f,
                "native archive arch mismatch: requested {requested}, found cputype=0x{found_cputype:08x} cpusubtype=0x{found_cpusubtype:08x}"
            ),
            Self::Malformed(s) => write!(f, "malformed native archive: {s}"),
        }
    }
}

impl std::error::Error for ArchiveError {}

/// Unified error type across `air2` container parsing, bitcode decoding,
/// pluggable frontends, lowering, validation, and code generation backends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AirError {
    Metallib(String),
    Archive(ArchiveError),
    Bitstream(String),
    Bitcode(String),
    Lower(String),
    Validate(String),
    Backend(String),
    NoFrontend(u32),
    NoBackend(u32),
    InvalidInput(String),
    Unsupported(String),
    Refused(Box<Air2Refusal>),
}

impl AirError {
    /// Wrap a structured [`Air2Refusal`] into [`AirError::Refused`].
    pub fn refused(refusal: Air2Refusal) -> Self {
        Self::Refused(Box::new(refusal))
    }

    /// Borrow the underlying [`Air2Refusal`] if this error is a typed capability refusal.
    pub fn refusal(&self) -> Option<&Air2Refusal> {
        match self {
            Self::Refused(r) => Some(r),
            _ => None,
        }
    }

    /// Return true when this error represents a typed capability refusal rather than
    /// a parser or internal compiler failure.
    pub fn is_refusal(&self) -> bool {
        matches!(self, Self::Refused(_))
    }
}

impl From<Air2Refusal> for AirError {
    fn from(r: Air2Refusal) -> Self {
        Self::Refused(Box::new(r))
    }
}

impl From<ArchiveError> for AirError {
    fn from(e: ArchiveError) -> Self {
        Self::Archive(e)
    }
}

impl fmt::Display for AirError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Metallib(s) => write!(f, "metallib parse error: {s}"),
            Self::Archive(e) => write!(f, "{e}"),
            Self::Bitstream(s) => write!(f, "bitstream error: {s}"),
            Self::Bitcode(s) => write!(f, "bitcode decode error: {s}"),
            Self::Lower(s) => write!(f, "air lowering error: {s}"),
            Self::Validate(s) => write!(f, "shader validation error: {s}"),
            Self::Backend(s) => write!(f, "shader backend error: {s}"),
            Self::NoFrontend(fmt_id) => {
                write!(f, "no frontend registered for input format 0x{fmt_id:x}")
            }
            Self::NoBackend(fmt_id) => {
                write!(f, "no backend registered for target format 0x{fmt_id:x}")
            }
            Self::InvalidInput(s) => write!(f, "invalid input: {s}"),
            Self::Unsupported(s) => write!(f, "unsupported feature: {s}"),
            Self::Refused(r) => write!(f, "{r}"),
        }
    }
}

impl std::error::Error for AirError {}
