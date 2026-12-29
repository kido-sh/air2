// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Content-addressed persistent shader compilation cache for `air2`.
//!
//! Maps `SHA-256(air_bytes || entry_point || target_backend || target_caps_canon ||
//! compiler_version || compile_options_canon)` to compiled bytecode (SPIR-V / WGSL /
//! GLSL / AIRN) plus complete reflection metadata so a cache hit bypasses the entire
//! AIR parse + lower + emit pipeline.
//!
//! Designed for concurrent Copy-on-Write microVM fork children and Landlock sandboxes:
//! - Strict runtime mode toggle (`CacheMode::Off` performs zero filesystem I/O).
//! - Read-only mode (`CacheMode::ReadOnly`) issues zero write syscalls.
//! - Pinned `openat` + `O_NOFOLLOW` + `fstat` `S_ISREG`/ownership/size-cap verification.
//! - Atomic unique temp file + `fsync` + `renameat` publication.
//! - Full SHA-256 envelope verification with fail-safe bypass on any corruption.
//! - Bounded disk budget with deterministic LRU/mtime eviction under an epoch directory (`v1/`).

pub mod format;
pub mod key;
pub mod sha256;
pub mod store;

pub use format::{
    decode_envelope, encode_envelope, validate_artifact, CachedArtifact, CachedGraphicsInfo,
    CachedTgSlot, FormatError, DEFAULT_MAX_ENTRY_BYTES, ENVELOPE_HEADER_LEN, ENVELOPE_MAGIC,
    HARD_MAX_ENTRY_BYTES, MAX_CACHED_TG_SLOTS, MAX_ENTRY_POINT_BYTES,
};
pub use key::{
    default_compiler_version, hash_input_bytes, CacheKey, CacheKeyInput, CompileCacheOptions,
    InputDigest, MslMacroKey, AIR2_CACHE_COMPILER_EPOCH, AIR2_CACHE_SCHEMA_VERSION,
    DEFAULT_OPT_PASSES_BITS,
};
pub use sha256::{hex_encode_32, Sha256};
pub use store::{
    resolve_cache_config_from_env, resolve_cache_config_with_values, CacheConfig, CacheError,
    CacheMode, CacheStats, DiskCache, PutOutcome, DEFAULT_MAX_CACHE_BYTES,
    DEFAULT_TOUCH_INTERVAL_SECS,
};
