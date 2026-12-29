// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Content-addressed persistent disk cache store with POSIX `openat`/`O_NOFOLLOW` hardening,
//! atomic temp+rename publication, Landlock-safe read-only mode, and bounded LRU eviction.

use std::fmt;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, TryLockError};

use crate::format::{
    decode_envelope, encode_envelope, CachedArtifact, FormatError, DEFAULT_MAX_ENTRY_BYTES,
    ENVELOPE_HEADER_LEN, HARD_MAX_ENTRY_BYTES,
};
use crate::key::{CacheKey, AIR2_CACHE_SCHEMA_VERSION};

/// Default bounded disk budget (256 MiB).
pub const DEFAULT_MAX_CACHE_BYTES: u64 = 256 * 1024 * 1024;
/// Default interval between mtime refreshes on cache hits (1 hour).
pub const DEFAULT_TOUCH_INTERVAL_SECS: u64 = 3600;
/// Stale temporary file cleanup age (5 minutes).
const STALE_TMP_AGE_SECS: i64 = 300;
/// Periodic eviction sweep cadence (writes between scans when below soft estimate).
const DEFAULT_EVICT_SCAN_INTERVAL: u64 = 32;

/// Explicit runtime cache mode toggle.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CacheMode {
    /// Strict bypass: zero filesystem I/O, zero `mkdir`/`open`/`stat` syscalls.
    #[default]
    Off = 0,
    /// Read-only lookup mode for sandboxed / Landlock-restricted CoW fork children.
    /// Never issues write, `mkdir`, `unlink`, `rename`, or `utimens` syscalls.
    ReadOnly = 1,
    /// Full read-write mode with atomic temp+rename writes and bounded LRU eviction.
    ReadWrite = 2,
}

impl CacheMode {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Off),
            1 => Some(Self::ReadOnly),
            2 => Some(Self::ReadWrite),
            _ => None,
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "none" | "false" | "disabled" => Some(Self::Off),
            "ro" | "readonly" | "read-only" | "read_only" => Some(Self::ReadOnly),
            "1" | "on" | "true" | "rw" | "readwrite" | "read-write" | "read_write" => {
                Some(Self::ReadWrite)
            }
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::ReadOnly => "ro",
            Self::ReadWrite => "rw",
        }
    }
}

/// Configuration for opening a [`DiskCache`].
#[derive(Debug, Clone)]
pub struct CacheConfig {
    /// Root cache directory (entries are stored under `<dir>/v<schema>/<xx>/<sha256>.a2c`).
    /// Ignored without touching the filesystem when `mode == CacheMode::Off`.
    pub dir: PathBuf,
    /// Strict cache mode (`Off`, `ReadOnly`, or `ReadWrite`).
    pub mode: CacheMode,
    /// Maximum on-disk byte budget (`0` selects [`DEFAULT_MAX_CACHE_BYTES`]).
    pub max_bytes: u64,
    /// Per-entry file size hard cap (`0` selects [`DEFAULT_MAX_ENTRY_BYTES`]).
    pub max_entry_bytes: u32,
    /// Whether to `fsync` temp file and shard directory before/after atomic rename.
    /// Defaults to `false` because envelopes are SHA-256 verified on read and torn writes
    /// degrade cleanly to misses without risking corruption.
    pub fsync_writes: bool,
    /// Minimum seconds between mtime refreshes on cache hit (`0` = always refresh).
    /// Ignored in `ReadOnly` and `Off` modes.
    pub touch_interval_secs: u64,
}

impl CacheConfig {
    pub fn disabled() -> Self {
        Self {
            dir: PathBuf::new(),
            mode: CacheMode::Off,
            max_bytes: DEFAULT_MAX_CACHE_BYTES,
            max_entry_bytes: DEFAULT_MAX_ENTRY_BYTES,
            fsync_writes: false,
            touch_interval_secs: DEFAULT_TOUCH_INTERVAL_SECS,
        }
    }

    pub fn read_write(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            mode: CacheMode::ReadWrite,
            max_bytes: DEFAULT_MAX_CACHE_BYTES,
            max_entry_bytes: DEFAULT_MAX_ENTRY_BYTES,
            fsync_writes: false,
            touch_interval_secs: DEFAULT_TOUCH_INTERVAL_SECS,
        }
    }

    pub fn read_only(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            mode: CacheMode::ReadOnly,
            max_bytes: DEFAULT_MAX_CACHE_BYTES,
            max_entry_bytes: DEFAULT_MAX_ENTRY_BYTES,
            fsync_writes: false,
            touch_interval_secs: 0,
        }
    }

    pub fn effective_max_bytes(&self) -> u64 {
        if self.max_bytes == 0 {
            DEFAULT_MAX_CACHE_BYTES
        } else {
            self.max_bytes
        }
    }

    pub fn effective_max_entry_bytes(&self) -> usize {
        if self.max_entry_bytes == 0 {
            DEFAULT_MAX_ENTRY_BYTES as usize
        } else {
            self.max_entry_bytes.min(HARD_MAX_ENTRY_BYTES) as usize
        }
    }
}

/// Resolve [`CacheConfig`] from CLI overrides and `KIDO_AIR_CACHE` / `KIDO_AIR_CACHE_DIR`.
///
/// Precedence:
/// 1. Explicit `override_mode` (`Some(CacheMode::Off)` is a strict kill-switch).
/// 2. `KIDO_AIR_CACHE` env var (`off|0|none` kills cache even if dir is set).
/// 3. If mode is unspecified and an explicit directory (`override_dir` or `KIDO_AIR_CACHE_DIR`)
///    is non-empty and not `"none"`/`"0"`/`"off"`, defaults to `ReadWrite`.
/// 4. If both mode and dir are unset, defaults to `CacheMode::Off` (zero I/O).
pub fn resolve_cache_config_from_env(
    override_mode: Option<CacheMode>,
    override_dir: Option<&str>,
) -> Result<CacheConfig, CacheError> {
    let env_mode_raw = std::env::var("KIDO_AIR_CACHE").ok();
    let env_dir_raw = std::env::var("KIDO_AIR_CACHE_DIR").ok();
    let xdg_raw = std::env::var("XDG_CACHE_HOME").ok();
    let home_raw = std::env::var("HOME")
        .ok()
        .or_else(|| std::env::var("LOCALAPPDATA").ok());
    resolve_cache_config_with_values(
        override_mode,
        override_dir,
        env_mode_raw.as_deref(),
        env_dir_raw.as_deref(),
        xdg_raw.as_deref(),
        home_raw.as_deref(),
    )
}

pub fn resolve_cache_config_with_values(
    override_mode: Option<CacheMode>,
    override_dir: Option<&str>,
    env_mode: Option<&str>,
    env_dir: Option<&str>,
    xdg_cache_home: Option<&str>,
    home: Option<&str>,
) -> Result<CacheConfig, CacheError> {
    let raw_dir = override_dir
        .filter(|s| !s.is_empty())
        .or_else(|| env_dir.filter(|s| !s.is_empty()));

    let dir_disabled = raw_dir.is_some_and(|d| {
        matches!(
            d.trim().to_ascii_lowercase().as_str(),
            "none" | "0" | "off" | "false" | "disabled"
        )
    });

    let mode = if let Some(m) = override_mode {
        m
    } else if let Some(ms) = env_mode.filter(|s| !s.trim().is_empty()) {
        CacheMode::parse_str(ms).ok_or_else(|| {
            CacheError::InvalidConfig(format!("invalid KIDO_AIR_CACHE value '{ms}'"))
        })?
    } else if raw_dir.is_some() && !dir_disabled {
        CacheMode::ReadWrite
    } else {
        CacheMode::Off
    };

    if mode == CacheMode::Off || dir_disabled {
        return Ok(CacheConfig::disabled());
    }

    let dir = if let Some(d) = raw_dir {
        PathBuf::from(d)
    } else if let Some(xdg) = xdg_cache_home.filter(|s| Path::new(s).is_absolute()) {
        PathBuf::from(xdg).join("kido").join("air-cache")
    } else if let Some(h) = home.filter(|s| Path::new(s).is_absolute()) {
        #[cfg(windows)]
        {
            PathBuf::from(h).join("kido").join("air-cache")
        }
        #[cfg(not(windows))]
        {
            PathBuf::from(h).join(".cache").join("kido").join("air-cache")
        }
    } else {
        return Ok(CacheConfig::disabled());
    };

    Ok(CacheConfig {
        dir,
        mode,
        max_bytes: DEFAULT_MAX_CACHE_BYTES,
        max_entry_bytes: DEFAULT_MAX_ENTRY_BYTES,
        fsync_writes: false,
        touch_interval_secs: DEFAULT_TOUCH_INTERVAL_SECS,
    })
}

/// Snapshot of cumulative lock-free cache counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub puts: u64,
    pub evictions: u64,
    pub corruptions: u64,
    pub io_errors: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub estimated_bytes: u64,
}

/// Result of a [`DiskCache::put`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PutOutcome {
    Stored,
    Disabled,
    ReadOnlySkipped,
    SkippedTooLarge,
    Failed,
}

/// Errors returned by [`DiskCache`] operations.
#[derive(Debug)]
pub enum CacheError {
    InvalidConfig(String),
    UnsafePath(String),
    Format(FormatError),
    Io(io::Error),
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(m) => write!(f, "invalid cache config: {m}"),
            Self::UnsafePath(m) => write!(f, "unsafe cache path rejected: {m}"),
            Self::Format(e) => write!(f, "{e}"),
            Self::Io(e) => write!(f, "cache I/O error: {e}"),
        }
    }
}

impl std::error::Error for CacheError {}

impl From<FormatError> for CacheError {
    fn from(e: FormatError) -> Self {
        Self::Format(e)
    }
}

impl From<io::Error> for CacheError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

struct AtomicStats {
    hits: AtomicU64,
    misses: AtomicU64,
    puts: AtomicU64,
    evictions: AtomicU64,
    corruptions: AtomicU64,
    io_errors: AtomicU64,
    bytes_read: AtomicU64,
    bytes_written: AtomicU64,
    estimated_bytes: AtomicU64,
}

impl AtomicStats {
    const fn new() -> Self {
        Self {
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            puts: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            corruptions: AtomicU64::new(0),
            io_errors: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            bytes_written: AtomicU64::new(0),
            estimated_bytes: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> CacheStats {
        CacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            puts: self.puts.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            corruptions: self.corruptions.load(Ordering::Relaxed),
            io_errors: self.io_errors.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            bytes_written: self.bytes_written.load(Ordering::Relaxed),
            estimated_bytes: self.estimated_bytes.load(Ordering::Relaxed),
        }
    }
}

fn epoch_dir_name() -> String {
    format!("v{AIR2_CACHE_SCHEMA_VERSION}")
}

fn is_lower_hex_byte(b: u8) -> bool {
    matches!(b, b'0'..=b'9' | b'a'..=b'f')
}

fn is_valid_shard_name(s: &str) -> bool {
    s.len() == 2 && s.bytes().all(is_lower_hex_byte)
}

fn is_valid_entry_filename(shard: &str, name: &str) -> bool {
    // Exact format: "<64-lowercase-hex>.a2c" whose first 2 hex chars equal the shard dir name.
    name.len() == 68
        && name.ends_with(".a2c")
        && name.starts_with(shard)
        && name[..64].bytes().all(is_lower_hex_byte)
}

fn is_valid_tmp_filename(name: &str) -> bool {
    // Format: ".tmp.<16-hex>.<pid>.<seq>.<attempt>"
    let Some(rest) = name.strip_prefix(".tmp.") else {
        return false;
    };
    rest.len() > 17
        && rest.as_bytes()[16] == b'.'
        && rest[..16].bytes().all(is_lower_hex_byte)
}

fn validate_path_syntax(path: &Path) -> Result<(), CacheError> {
    if path.as_os_str().is_empty() {
        return Err(CacheError::InvalidConfig(
            "cache directory path is empty".to_string(),
        ));
    }
    if !path.is_absolute() {
        return Err(CacheError::UnsafePath(
            "cache directory must be an absolute path".to_string(),
        ));
    }
    for comp in path.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(CacheError::UnsafePath(
                "cache directory path must not contain '..' components".to_string(),
            ));
        }
    }
    Ok(())
}

/// Thread-safe, concurrent-process-safe content-addressed persistent shader cache.
pub struct DiskCache {
    mode: CacheMode,
    max_bytes: u64,
    max_entry_bytes: usize,
    fsync_writes: bool,
    touch_interval_secs: u64,
    stats: AtomicStats,
    tmp_seq: AtomicU64,
    evict_lock: Mutex<()>,
    backend: PlatformBackend,
}

impl fmt::Debug for DiskCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DiskCache")
            .field("mode", &self.mode)
            .field("max_bytes", &self.max_bytes)
            .field("max_entry_bytes", &self.max_entry_bytes)
            .field("fsync_writes", &self.fsync_writes)
            .finish()
    }
}

impl DiskCache {
    /// Construct a disabled (`CacheMode::Off`) cache performing zero filesystem syscalls.
    pub fn disabled() -> Self {
        Self {
            mode: CacheMode::Off,
            max_bytes: DEFAULT_MAX_CACHE_BYTES,
            max_entry_bytes: DEFAULT_MAX_ENTRY_BYTES as usize,
            fsync_writes: false,
            touch_interval_secs: 0,
            stats: AtomicStats::new(),
            tmp_seq: AtomicU64::new(1),
            evict_lock: Mutex::new(()),
            backend: PlatformBackend::Disabled,
        }
    }

    /// Open a persistent disk cache according to `config`.
    ///
    /// When `config.mode == CacheMode::Off`, returns immediately with ZERO filesystem I/O.
    pub fn open(config: CacheConfig) -> Result<Self, CacheError> {
        if config.mode == CacheMode::Off {
            return Ok(Self::disabled());
        }
        validate_path_syntax(&config.dir)?;
        let max_bytes = config.effective_max_bytes();
        let max_entry_bytes = config.effective_max_entry_bytes();
        let backend = PlatformBackend::open(&config.dir, config.mode)?;
        Ok(Self {
            mode: config.mode,
            max_bytes,
            max_entry_bytes,
            fsync_writes: config.fsync_writes && config.mode == CacheMode::ReadWrite,
            touch_interval_secs: config.touch_interval_secs,
            stats: AtomicStats::new(),
            tmp_seq: AtomicU64::new(1),
            evict_lock: Mutex::new(()),
            backend,
        })
    }

    /// Open a persistent disk cache, degrading cleanly to [`CacheMode::Off`] on any I/O,
    /// permission, Landlock, or unsafe-path failure so compilation never fails.
    pub fn open_or_bypass(config: CacheConfig) -> Self {
        Self::open(config).unwrap_or_else(|_| Self::disabled())
    }

    /// Active mode of this cache handle.
    pub fn mode(&self) -> CacheMode {
        self.mode
    }

    /// Whether disk reads are enabled (`ReadOnly` or `ReadWrite`).
    pub fn is_enabled(&self) -> bool {
        self.mode != CacheMode::Off
    }

    /// Maximum single cache file size accepted by this handle (`min(max_entry_bytes, max_bytes)`).
    pub fn max_single_entry_bytes(&self) -> usize {
        (self.max_entry_bytes as u64)
            .min(self.max_bytes)
            .min(HARD_MAX_ENTRY_BYTES as u64) as usize
    }

    /// Current cumulative statistics snapshot.
    pub fn stats(&self) -> CacheStats {
        self.stats.snapshot()
    }

    /// Look up a cached shader artifact and reflection metadata by content key.
    ///
    /// - In `CacheMode::Off`: performs ZERO filesystem I/O and returns `Ok(None)`.
    /// - Entries exceeding this handle's local `max_entry_bytes` policy return a clean miss
    ///   without deleting the file (another handle with a larger cap may still use it).
    /// - Genuine corruption/truncation/checksum/key mismatch increments `corruptions` + `misses`,
    ///   best-effort unlinks only the exact matching `(dev, ino)` regular file in `ReadWrite`
    ///   mode (never in `ReadOnly`), and returns `Ok(None)` so callers cleanly recompile live.
    pub fn get(&self, key: &CacheKey) -> Result<Option<CachedArtifact>, CacheError> {
        if self.mode == CacheMode::Off {
            return Ok(None);
        }
        let hex = key.to_hex();
        let shard = &hex[0..2];
        let fname = format!("{hex}.a2c");
        match self.backend.read_entry(
            shard,
            &fname,
            self.mode,
            self.max_entry_bytes,
            self.touch_interval_secs,
        ) {
            ReadOutcome::Miss | ReadOutcome::TooLarge => {
                self.stats.misses.fetch_add(1, Ordering::Relaxed);
                Ok(None)
            }
            ReadOutcome::CorruptOrUnsafe(file_id) => {
                self.stats.corruptions.fetch_add(1, Ordering::Relaxed);
                self.stats.misses.fetch_add(1, Ordering::Relaxed);
                if self.mode == CacheMode::ReadWrite {
                    if let Some(id) = file_id {
                        self.backend.try_unlink_matching_regular(shard, &fname, id);
                    }
                }
                Ok(None)
            }
            ReadOutcome::IoError => {
                self.stats.io_errors.fetch_add(1, Ordering::Relaxed);
                self.stats.misses.fetch_add(1, Ordering::Relaxed);
                Ok(None)
            }
            ReadOutcome::Hit { data: raw, file_id } => {
                match decode_envelope(&raw, key, self.max_entry_bytes) {
                    Ok(art) => {
                        self.stats.hits.fetch_add(1, Ordering::Relaxed);
                        self.stats
                            .bytes_read
                            .fetch_add(raw.len() as u64, Ordering::Relaxed);
                        Ok(Some(art))
                    }
                    Err(_) => {
                        self.stats.corruptions.fetch_add(1, Ordering::Relaxed);
                        self.stats.misses.fetch_add(1, Ordering::Relaxed);
                        if self.mode == CacheMode::ReadWrite {
                            if let Some(id) = file_id {
                                self.backend.try_unlink_matching_regular(shard, &fname, id);
                            }
                        }
                        Ok(None)
                    }
                }
            }
        }
    }

    /// Atomically publish a compiled shader artifact and reflection metadata into the cache.
    ///
    /// - In `CacheMode::Off`: zero filesystem I/O, returns `Ok(PutOutcome::Disabled)`.
    /// - In `CacheMode::ReadOnly`: zero filesystem I/O, returns `Ok(PutOutcome::ReadOnlySkipped)`.
    pub fn put(&self, key: &CacheKey, artifact: &CachedArtifact) -> Result<PutOutcome, CacheError> {
        match self.mode {
            CacheMode::Off => return Ok(PutOutcome::Disabled),
            CacheMode::ReadOnly => return Ok(PutOutcome::ReadOnlySkipped),
            CacheMode::ReadWrite => {}
        }

        let max_single = self.max_single_entry_bytes();
        let encoded = match encode_envelope(key, artifact, max_single) {
            Ok(bytes) => bytes,
            Err(FormatError::Oversize) => return Ok(PutOutcome::SkippedTooLarge),
            Err(e) => return Err(CacheError::Format(e)),
        };

        let hex = key.to_hex();
        let shard = &hex[0..2];
        let fname = format!("{hex}.a2c");
        let seq = self.tmp_seq.fetch_add(1, Ordering::Relaxed);

        if let Err(err) = self
            .backend
            .write_entry_atomic(shard, &fname, &encoded, seq, self.fsync_writes)
        {
            self.stats.io_errors.fetch_add(1, Ordering::Relaxed);
            return Err(err);
        }

        let written = encoded.len() as u64;
        let puts = self.stats.puts.fetch_add(1, Ordering::Relaxed) + 1;
        self.stats
            .bytes_written
            .fetch_add(written, Ordering::Relaxed);
        let est = self
            .stats
            .estimated_bytes
            .fetch_add(written, Ordering::Relaxed)
            + written;

        // Always reconcile on the first write of a handle (`puts == 1`) so short-lived
        // processes (such as `air2 compile`) strictly enforce the shared disk budget.
        let frequent_check = self.max_bytes <= 1024 * 1024;
        if puts == 1
            || est > self.max_bytes
            || frequent_check
            || puts.is_multiple_of(DEFAULT_EVICT_SCAN_INTERVAL)
        {
            self.evict_if_needed(Some((shard, &fname)));
        }

        Ok(PutOutcome::Stored)
    }

    /// Best-effort cache store that swallows I/O failures (incrementing `io_errors`) so
    /// callers never fail shader compilation on unwritable or full disks.
    pub fn put_best_effort(&self, key: &CacheKey, artifact: &CachedArtifact) -> PutOutcome {
        self.put(key, artifact).unwrap_or(PutOutcome::Failed)
    }

    /// Purge all cached entries and stale temp files inside the active schema epoch (`v<N>/`).
    ///
    /// Active in-flight temporary files younger than 5 minutes are preserved so concurrent
    /// writers are not disrupted. No-op in `Off` or `ReadOnly` mode.
    pub fn purge(&self) -> Result<u64, CacheError> {
        if self.mode != CacheMode::ReadWrite {
            return Ok(0);
        }
        let _guard = self.evict_lock.lock().unwrap_or_else(|e| e.into_inner());
        let (removed, complete) = self.backend.purge_epoch()?;
        if complete {
            self.stats.estimated_bytes.store(0, Ordering::Relaxed);
        }
        Ok(removed)
    }

    /// Trigger an explicit bounded-budget LRU/mtime eviction sweep.
    pub fn evict_if_needed(&self, protect: Option<(&str, &str)>) {
        if self.mode != CacheMode::ReadWrite {
            return;
        }
        let _guard = match self.evict_lock.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
            Err(TryLockError::WouldBlock) => return,
        };
        if let Ok(Some(sweep)) = self.backend.evict_to_budget(self.max_bytes, protect) {
            if sweep.evicted > 0 {
                self.stats
                    .evictions
                    .fetch_add(sweep.evicted, Ordering::Relaxed);
            }
            if sweep.scan_complete {
                self.stats
                    .estimated_bytes
                    .store(sweep.remaining_bytes, Ordering::Relaxed);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileIdentity {
    dev: u64,
    ino: u64,
}

enum ReadOutcome {
    Hit {
        data: Vec<u8>,
        file_id: Option<FileIdentity>,
    },
    Miss,
    TooLarge,
    CorruptOrUnsafe(Option<FileIdentity>),
    IoError,
}

struct EvictSweepResult {
    evicted: u64,
    remaining_bytes: u64,
    scan_complete: bool,
}

#[derive(Debug, Clone)]
struct EvictCandidate {
    mtime_ns: i128,
    shard: String,
    name: String,
    size: u64,
    file_id: Option<FileIdentity>,
}

// ---------------------------------------------------------------------------
// Unix implementation: pinned directory FDs + openat + O_NOFOLLOW + fstat
// ---------------------------------------------------------------------------
#[cfg(unix)]
mod unix_impl {
    use super::*;
    use std::ffi::{CStr, CString};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd, RawFd};
    use std::sync::OnceLock;
    use std::time::{SystemTime, UNIX_EPOCH};

    pub(super) enum PlatformBackend {
        Disabled,
        Unix {
            root_fd: OwnedFd,
            epoch_fd: OnceLock<OwnedFd>,
            euid: libc::uid_t,
        },
    }

    fn last_os_err() -> io::Error {
        io::Error::last_os_error()
    }

    fn cstr_from_str(s: &str) -> Result<CString, CacheError> {
        CString::new(s).map_err(|_| CacheError::UnsafePath("path contains NUL".to_string()))
    }

    fn cstr_from_os(s: &std::ffi::OsStr) -> Result<CString, CacheError> {
        CString::new(s.as_bytes())
            .map_err(|_| CacheError::UnsafePath("path contains NUL".to_string()))
    }

    fn file_id_from_stat(st: &libc::stat) -> FileIdentity {
        #[allow(clippy::unnecessary_cast)]
        FileIdentity {
            dev: st.st_dev as u64,
            ino: st.st_ino as u64,
        }
    }

    fn check_dir_stat(st: &libc::stat, euid: libc::uid_t, read_only: bool) -> Result<(), CacheError> {
        if (st.st_mode & libc::S_IFMT) != libc::S_IFDIR {
            return Err(CacheError::UnsafePath(
                "cache directory is not a directory".to_string(),
            ));
        }
        if (st.st_mode & 0o002) != 0 {
            return Err(CacheError::UnsafePath(
                "cache directory must not be world-writable".to_string(),
            ));
        }
        let owner_ok = st.st_uid == euid || (read_only && st.st_uid == 0);
        if !owner_ok {
            return Err(CacheError::UnsafePath(
                "cache directory ownership mismatch".to_string(),
            ));
        }
        Ok(())
    }

    fn fstat_fd(fd: RawFd) -> io::Result<libc::stat> {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd, &mut st) } != 0 {
            return Err(last_os_err());
        }
        Ok(st)
    }

    fn fstatat_nofollow(dir_fd: RawFd, name: &CStr) -> io::Result<libc::stat> {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstatat(dir_fd, name.as_ptr(), &mut st, libc::AT_SYMLINK_NOFOLLOW) } != 0
        {
            return Err(last_os_err());
        }
        Ok(st)
    }

    fn openat_dir_nofollow(parent_fd: RawFd, name: &CStr) -> io::Result<OwnedFd> {
        let fd = unsafe {
            libc::openat(
                parent_fd,
                name.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(last_os_err());
        }
        Ok(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    fn openat_dir_follow(parent_fd: RawFd, name: &CStr) -> io::Result<OwnedFd> {
        let fd = unsafe {
            libc::openat(
                parent_fd,
                name.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(last_os_err());
        }
        Ok(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    /// Walk from `/` using pinned `openat` descriptors consistently in both RO and RW modes.
    /// Intermediate ancestor symlinks are permitted only when owned by root or `euid`; the
    /// final cache root directory is ALWAYS opened with `O_NOFOLLOW`.
    fn open_pinned_root(dir: &Path, euid: libc::uid_t, read_only: bool) -> Result<OwnedFd, CacheError> {
        let slash = c"/";
        let root_raw = unsafe {
            libc::open(
                slash.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        };
        if root_raw < 0 {
            return Err(CacheError::Io(last_os_err()));
        }
        let mut cur_fd = unsafe { OwnedFd::from_raw_fd(root_raw) };

        let names: Vec<CString> = dir
            .components()
            .filter_map(|c| match c {
                Component::Normal(os) => Some(cstr_from_os(os)),
                _ => None,
            })
            .collect::<Result<Vec<_>, _>>()?;

        for (idx, c_name) in names.iter().enumerate() {
            let is_last = idx + 1 == names.len();
            if !read_only {
                let rc = unsafe { libc::mkdirat(cur_fd.as_raw_fd(), c_name.as_ptr(), 0o700) };
                if rc != 0 {
                    let err = last_os_err();
                    if err.raw_os_error() != Some(libc::EEXIST)
                        && err.raw_os_error() != Some(libc::EISDIR)
                        && err.raw_os_error() != Some(libc::EACCES)
                        && err.raw_os_error() != Some(libc::EROFS)
                    {
                        return Err(CacheError::Io(err));
                    }
                }
            }

            let next_fd = match openat_dir_nofollow(cur_fd.as_raw_fd(), c_name) {
                Ok(fd) => fd,
                Err(e)
                    if !is_last
                        && (e.raw_os_error() == Some(libc::ELOOP)
                            || e.raw_os_error() == Some(libc::ENOTDIR)) =>
                {
                    // Ancestor symlink (macOS returns ENOTDIR for O_DIRECTORY|O_NOFOLLOW on a
                    // symlink, Linux returns ELOOP): allow only if owned by root or effective UID.
                    let lst = fstatat_nofollow(cur_fd.as_raw_fd(), c_name)?;
                    let is_lnk = (lst.st_mode & libc::S_IFMT) == libc::S_IFLNK;
                    if is_lnk && (lst.st_uid == 0 || lst.st_uid == euid) {
                        openat_dir_follow(cur_fd.as_raw_fd(), c_name).map_err(|fe| {
                            if fe.raw_os_error() == Some(libc::ENOTDIR) {
                                CacheError::UnsafePath(
                                    "ancestor symlink does not resolve to a directory".to_string(),
                                )
                            } else {
                                CacheError::Io(fe)
                            }
                        })?
                    } else if !is_lnk {
                        return Err(CacheError::UnsafePath(format!(
                            "cache path '{}' contains a non-directory ancestor",
                            dir.display()
                        )));
                    } else {
                        return Err(CacheError::UnsafePath(
                            "untrusted symlink in cache directory ancestor path".to_string(),
                        ));
                    }
                }
                Err(e)
                    if e.raw_os_error() == Some(libc::ELOOP)
                        || e.raw_os_error() == Some(libc::ENOTDIR) =>
                {
                    return Err(CacheError::UnsafePath(format!(
                        "cache path '{}' contains a symlink or non-directory",
                        dir.display()
                    )));
                }
                Err(e) => return Err(CacheError::Io(e)),
            };
            cur_fd = next_fd;
        }

        let root_st = fstat_fd(cur_fd.as_raw_fd())?;
        check_dir_stat(&root_st, euid, read_only)?;
        Ok(cur_fd)
    }

    fn read_exact_and_eof(fd: RawFd, expected_len: usize) -> io::Result<Option<Vec<u8>>> {
        let mut buf = vec![0u8; expected_len];
        let mut done = 0usize;
        while done < expected_len {
            let n = unsafe {
                libc::read(
                    fd,
                    buf.as_mut_ptr().add(done).cast::<libc::c_void>(),
                    expected_len - done,
                )
            };
            if n < 0 {
                let err = last_os_err();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            if n == 0 {
                return Ok(None);
            }
            done += n as usize;
        }
        let mut extra = [0u8; 1];
        loop {
            let n = unsafe { libc::read(fd, extra.as_mut_ptr().cast::<libc::c_void>(), 1) };
            if n < 0 {
                let err = last_os_err();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            if n == 0 {
                return Ok(Some(buf));
            }
            return Ok(None);
        }
    }

    fn write_all_fd(fd: RawFd, data: &[u8]) -> io::Result<()> {
        let mut done = 0usize;
        while done < data.len() {
            let n = unsafe {
                libc::write(
                    fd,
                    data.as_ptr().add(done).cast::<libc::c_void>(),
                    data.len() - done,
                )
            };
            if n < 0 {
                let err = last_os_err();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            if n == 0 {
                return Err(io::Error::new(io::ErrorKind::WriteZero, "short write"));
            }
            done += n as usize;
        }
        Ok(())
    }

    struct TempUnlinkGuard<'a> {
        dir_fd: RawFd,
        name: &'a CStr,
        armed: bool,
    }

    impl<'a> TempUnlinkGuard<'a> {
        fn new(dir_fd: RawFd, name: &'a CStr) -> Self {
            Self {
                dir_fd,
                name,
                armed: true,
            }
        }
        fn disarm(&mut self) {
            self.armed = false;
        }
    }

    impl Drop for TempUnlinkGuard<'_> {
        fn drop(&mut self) {
            if self.armed {
                unsafe {
                    libc::unlinkat(self.dir_fd, self.name.as_ptr(), 0);
                }
            }
        }
    }

    /// Independent open file description lock so even `fork()` children sharing a parent's
    /// `root_fd` mutually exclude each other during eviction and purge sweeps.
    struct FreshFlockGuard {
        fd: OwnedFd,
    }

    enum FlockTryResult {
        Acquired(FreshFlockGuard),
        Contended,
        Err(io::Error),
    }

    impl FreshFlockGuard {
        fn try_lock(root_fd: RawFd) -> FlockTryResult {
            let dot = c".";
            let fresh_raw = unsafe {
                libc::openat(
                    root_fd,
                    dot.as_ptr(),
                    libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
                )
            };
            if fresh_raw < 0 {
                return FlockTryResult::Err(last_os_err());
            }
            let fd = unsafe { OwnedFd::from_raw_fd(fresh_raw) };
            let rc = unsafe { libc::flock(fd.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
            if rc == 0 {
                FlockTryResult::Acquired(Self { fd })
            } else {
                let err = last_os_err();
                if err.raw_os_error() == Some(libc::EWOULDBLOCK)
                    || err.raw_os_error() == Some(libc::EAGAIN)
                {
                    FlockTryResult::Contended
                } else {
                    FlockTryResult::Err(err)
                }
            }
        }
    }

    impl Drop for FreshFlockGuard {
        fn drop(&mut self) {
            unsafe {
                libc::flock(self.fd.as_raw_fd(), libc::LOCK_UN);
            }
        }
    }

    fn now_secs() -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0)
    }

    fn stat_mtime_ns(st: &libc::stat) -> i128 {
        #[allow(clippy::unnecessary_cast)]
        {
            (st.st_mtime as i128) * 1_000_000_000 + (st.st_mtime_nsec as i128)
        }
    }

    fn set_errno(val: libc::c_int) {
        #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
        unsafe {
            *libc::__error() = val;
        }
        #[cfg(any(target_os = "linux", target_os = "android"))]
        unsafe {
            *libc::__errno_location() = val;
        }
    }

    fn list_dir_names(dir_fd: RawFd) -> io::Result<(Vec<String>, bool)> {
        let dot = c".";
        let fresh_fd = unsafe {
            libc::openat(
                dir_fd,
                dot.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        };
        if fresh_fd < 0 {
            return Err(last_os_err());
        }
        let dp = unsafe { libc::fdopendir(fresh_fd) };
        if dp.is_null() {
            let err = last_os_err();
            unsafe { libc::close(fresh_fd) };
            return Err(err);
        }
        let mut names = Vec::new();
        let mut complete = true;
        loop {
            set_errno(0);
            let ent = unsafe { libc::readdir(dp) };
            if ent.is_null() {
                let err = last_os_err();
                if err.raw_os_error().unwrap_or(0) != 0 {
                    complete = false;
                }
                break;
            }
            let c_name = unsafe { CStr::from_ptr((*ent).d_name.as_ptr()) };
            if let Ok(s) = c_name.to_str() {
                if s != "." && s != ".." {
                    names.push(s.to_string());
                }
            }
        }
        unsafe { libc::closedir(dp) };
        Ok((names, complete))
    }

    fn fsync_dir_checked(fd: RawFd) -> Result<(), CacheError> {
        if unsafe { libc::fsync(fd) } != 0 {
            let err = last_os_err();
            let raw = err.raw_os_error();
            // Some filesystems do not support fsync on directory descriptors.
            if raw != Some(libc::EINVAL)
                && raw != Some(libc::EROFS)
                && raw != Some(libc::EOPNOTSUPP)
            {
                return Err(CacheError::Io(err));
            }
        }
        Ok(())
    }

    impl PlatformBackend {
        pub(super) fn open(dir: &Path, mode: CacheMode) -> Result<Self, CacheError> {
            let read_only = mode == CacheMode::ReadOnly;
            let euid = unsafe { libc::geteuid() };
            let root_fd = open_pinned_root(dir, euid, read_only)?;

            let epoch_lock = OnceLock::new();
            let epoch_name = epoch_dir_name();
            let c_epoch = cstr_from_str(&epoch_name)?;
            if read_only {
                match openat_dir_nofollow(root_fd.as_raw_fd(), &c_epoch) {
                    Ok(fd) => {
                        let st = fstat_fd(fd.as_raw_fd())?;
                        check_dir_stat(&st, euid, true)?;
                        let _ = epoch_lock.set(fd);
                    }
                    Err(e) if e.raw_os_error() == Some(libc::ENOENT) => {
                        // Retry lazily on future get() calls once a writer creates v<N>/.
                    }
                    Err(e)
                        if e.raw_os_error() == Some(libc::ELOOP)
                            || e.raw_os_error() == Some(libc::ENOTDIR) =>
                    {
                        return Err(CacheError::UnsafePath(
                            "epoch cache directory is a symlink or non-directory".to_string(),
                        ));
                    }
                    Err(e) => return Err(CacheError::Io(e)),
                }
            } else {
                let rc = unsafe { libc::mkdirat(root_fd.as_raw_fd(), c_epoch.as_ptr(), 0o700) };
                if rc != 0 {
                    let err = last_os_err();
                    if err.raw_os_error() != Some(libc::EEXIST) {
                        return Err(CacheError::Io(err));
                    }
                }
                let fd = openat_dir_nofollow(root_fd.as_raw_fd(), &c_epoch).map_err(|e| {
                    if e.raw_os_error() == Some(libc::ELOOP)
                        || e.raw_os_error() == Some(libc::ENOTDIR)
                    {
                        CacheError::UnsafePath(
                            "epoch cache directory is a symlink or non-directory".to_string(),
                        )
                    } else {
                        CacheError::Io(e)
                    }
                })?;
                let st = fstat_fd(fd.as_raw_fd())?;
                check_dir_stat(&st, euid, false)?;
                let _ = epoch_lock.set(fd);
            }

            Ok(Self::Unix {
                root_fd,
                epoch_fd: epoch_lock,
                euid,
            })
        }

        fn resolve_epoch_fd(&self, read_only: bool) -> Option<RawFd> {
            let Self::Unix {
                root_fd,
                epoch_fd,
                euid,
            } = self
            else {
                return None;
            };
            if let Some(fd) = epoch_fd.get() {
                return Some(fd.as_raw_fd());
            }
            if !read_only {
                return None;
            }
            let c_epoch = cstr_from_str(&epoch_dir_name()).ok()?;
            let fd = openat_dir_nofollow(root_fd.as_raw_fd(), &c_epoch).ok()?;
            let st = fstat_fd(fd.as_raw_fd()).ok()?;
            check_dir_stat(&st, *euid, true).ok()?;
            let _ = epoch_fd.set(fd);
            epoch_fd.get().map(|f| f.as_raw_fd())
        }

        pub(super) fn read_entry(
            &self,
            shard: &str,
            fname: &str,
            mode: CacheMode,
            max_entry_bytes: usize,
            touch_interval_secs: u64,
        ) -> ReadOutcome {
            let Self::Unix { euid, .. } = self else {
                return ReadOutcome::Miss;
            };
            let read_only = mode == CacheMode::ReadOnly;
            let Some(epoch_raw) = self.resolve_epoch_fd(read_only) else {
                return ReadOutcome::Miss;
            };
            let (Ok(c_shard), Ok(c_fname)) = (cstr_from_str(shard), cstr_from_str(fname)) else {
                return ReadOutcome::CorruptOrUnsafe(None);
            };

            let shard_fd = match openat_dir_nofollow(epoch_raw, &c_shard) {
                Ok(fd) => fd,
                Err(e) if e.raw_os_error() == Some(libc::ENOENT) => return ReadOutcome::Miss,
                Err(e)
                    if e.raw_os_error() == Some(libc::ELOOP)
                        || e.raw_os_error() == Some(libc::ENOTDIR) =>
                {
                    return ReadOutcome::CorruptOrUnsafe(None);
                }
                Err(_) => return ReadOutcome::IoError,
            };
            let Ok(shard_st) = fstat_fd(shard_fd.as_raw_fd()) else {
                return ReadOutcome::IoError;
            };
            if check_dir_stat(&shard_st, *euid, read_only).is_err() {
                return ReadOutcome::CorruptOrUnsafe(None);
            }

            let raw_fd = unsafe {
                libc::openat(
                    shard_fd.as_raw_fd(),
                    c_fname.as_ptr(),
                    libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK,
                )
            };
            if raw_fd < 0 {
                let err = last_os_err();
                return match err.raw_os_error() {
                    Some(libc::ENOENT) => ReadOutcome::Miss,
                    Some(libc::ELOOP) | Some(libc::EISDIR) => ReadOutcome::CorruptOrUnsafe(None),
                    _ => ReadOutcome::IoError,
                };
            }
            let file_fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
            let Ok(st) = fstat_fd(file_fd.as_raw_fd()) else {
                return ReadOutcome::IoError;
            };
            let fid = file_id_from_stat(&st);
            if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
                return ReadOutcome::CorruptOrUnsafe(None);
            }
            if (st.st_mode & 0o002) != 0 {
                return ReadOutcome::CorruptOrUnsafe(Some(fid));
            }
            let owner_ok = st.st_uid == *euid || (read_only && st.st_uid == 0);
            if !owner_ok {
                return ReadOutcome::CorruptOrUnsafe(None);
            }
            if st.st_size < ENVELOPE_HEADER_LEN as libc::off_t {
                return ReadOutcome::CorruptOrUnsafe(Some(fid));
            }
            if (st.st_size as u64) > (max_entry_bytes as u64) {
                // Local handle policy limit: miss cleanly without deleting another handle's entry.
                return ReadOutcome::TooLarge;
            }

            let expected_len = st.st_size as usize;
            let data = match read_exact_and_eof(file_fd.as_raw_fd(), expected_len) {
                Ok(Some(buf)) => buf,
                Ok(None) => return ReadOutcome::CorruptOrUnsafe(Some(fid)),
                Err(_) => return ReadOutcome::IoError,
            };

            if !read_only {
                #[allow(clippy::unnecessary_cast)]
                let mtime_secs = st.st_mtime as i64;
                let should_touch = touch_interval_secs == 0
                    || now_secs().saturating_sub(mtime_secs) >= touch_interval_secs as i64;
                if should_touch {
                    unsafe {
                        libc::futimens(file_fd.as_raw_fd(), std::ptr::null());
                    }
                }
            }

            ReadOutcome::Hit {
                data,
                file_id: Some(fid),
            }
        }

        /// Unlink `fname` only if it is still the exact `(dev, ino)` regular file observed on read.
        pub(super) fn try_unlink_matching_regular(
            &self,
            shard: &str,
            fname: &str,
            expected: FileIdentity,
        ) {
            let Some(epoch_raw) = self.resolve_epoch_fd(false) else {
                return;
            };
            let (Ok(c_shard), Ok(c_fname)) = (cstr_from_str(shard), cstr_from_str(fname)) else {
                return;
            };
            let Ok(shard_fd) = openat_dir_nofollow(epoch_raw, &c_shard) else {
                return;
            };
            if let Ok(st) = fstatat_nofollow(shard_fd.as_raw_fd(), &c_fname) {
                if (st.st_mode & libc::S_IFMT) == libc::S_IFREG && file_id_from_stat(&st) == expected
                {
                    unsafe {
                        libc::unlinkat(shard_fd.as_raw_fd(), c_fname.as_ptr(), 0);
                    }
                }
            }
        }

        pub(super) fn write_entry_atomic(
            &self,
            shard: &str,
            fname: &str,
            data: &[u8],
            seq: u64,
            fsync_writes: bool,
        ) -> Result<(), CacheError> {
            let Self::Unix { euid, .. } = self else {
                return Err(CacheError::InvalidConfig(
                    "cache not opened for writing".to_string(),
                ));
            };
            let Some(epoch_raw) = self.resolve_epoch_fd(false) else {
                return Err(CacheError::InvalidConfig(
                    "cache not opened for writing".to_string(),
                ));
            };
            let c_shard = cstr_from_str(shard)?;
            let c_fname = cstr_from_str(fname)?;

            let shard_fd = match openat_dir_nofollow(epoch_raw, &c_shard) {
                Ok(fd) => fd,
                Err(e) if e.raw_os_error() == Some(libc::ENOENT) => {
                    let rc = unsafe { libc::mkdirat(epoch_raw, c_shard.as_ptr(), 0o700) };
                    if rc != 0 {
                        let err = last_os_err();
                        if err.raw_os_error() != Some(libc::EEXIST) {
                            return Err(CacheError::Io(err));
                        }
                    }
                    openat_dir_nofollow(epoch_raw, &c_shard)?
                }
                Err(e)
                    if e.raw_os_error() == Some(libc::ELOOP)
                        || e.raw_os_error() == Some(libc::ENOTDIR) =>
                {
                    return Err(CacheError::UnsafePath(
                        "cache shard path is a symlink or non-directory".to_string(),
                    ));
                }
                Err(e) => return Err(CacheError::Io(e)),
            };
            let shard_st = fstat_fd(shard_fd.as_raw_fd())?;
            check_dir_stat(&shard_st, *euid, false)?;

            if let Ok(dst_st) = fstatat_nofollow(shard_fd.as_raw_fd(), &c_fname) {
                if (dst_st.st_mode & libc::S_IFMT) != libc::S_IFREG {
                    return Err(CacheError::UnsafePath(
                        "refusing to overwrite non-regular cache entry".to_string(),
                    ));
                }
            }

            let pid = unsafe { libc::getpid() };
            let prefix = &fname[..fname.len().min(16)];
            let mut opened: Option<(OwnedFd, CString)> = None;
            for attempt in 0..8u32 {
                let tmp_str = format!(".tmp.{prefix}.{pid}.{seq}.{attempt}");
                let c_tmp = cstr_from_str(&tmp_str)?;
                let fd = unsafe {
                    libc::openat(
                        shard_fd.as_raw_fd(),
                        c_tmp.as_ptr(),
                        libc::O_WRONLY
                            | libc::O_CREAT
                            | libc::O_EXCL
                            | libc::O_NOFOLLOW
                            | libc::O_CLOEXEC,
                        0o600 as libc::c_uint,
                    )
                };
                if fd >= 0 {
                    opened = Some((unsafe { OwnedFd::from_raw_fd(fd) }, c_tmp));
                    break;
                }
                let err = last_os_err();
                if err.raw_os_error() != Some(libc::EEXIST) {
                    return Err(CacheError::Io(err));
                }
            }
            let (tmp_fd, c_tmp) = opened.ok_or_else(|| {
                CacheError::Io(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "failed to allocate unique temp cache filename",
                ))
            })?;

            let mut guard = TempUnlinkGuard::new(shard_fd.as_raw_fd(), &c_tmp);
            write_all_fd(tmp_fd.as_raw_fd(), data)?;
            if fsync_writes && unsafe { libc::fsync(tmp_fd.as_raw_fd()) } != 0 {
                return Err(CacheError::Io(last_os_err()));
            }
            let raw_tmp = std::os::unix::io::IntoRawFd::into_raw_fd(tmp_fd);
            if unsafe { libc::close(raw_tmp) } != 0 {
                return Err(CacheError::Io(last_os_err()));
            }

            if let Ok(dst_st) = fstatat_nofollow(shard_fd.as_raw_fd(), &c_fname) {
                if (dst_st.st_mode & libc::S_IFMT) != libc::S_IFREG {
                    return Err(CacheError::UnsafePath(
                        "refusing to rename over non-regular cache entry".to_string(),
                    ));
                }
            }

            if unsafe {
                libc::renameat(
                    shard_fd.as_raw_fd(),
                    c_tmp.as_ptr(),
                    shard_fd.as_raw_fd(),
                    c_fname.as_ptr(),
                )
            } != 0
            {
                return Err(CacheError::Io(last_os_err()));
            }
            guard.disarm();

            if fsync_writes {
                fsync_dir_checked(shard_fd.as_raw_fd())?;
            }
            Ok(())
        }

        pub(super) fn evict_to_budget(
            &self,
            max_bytes: u64,
            protect: Option<(&str, &str)>,
        ) -> Result<Option<EvictSweepResult>, CacheError> {
            let Self::Unix { root_fd, euid, .. } = self else {
                return Ok(None);
            };
            let Some(epoch_raw) = self.resolve_epoch_fd(false) else {
                return Ok(None);
            };

            let _flock = match FreshFlockGuard::try_lock(root_fd.as_raw_fd()) {
                FlockTryResult::Acquired(g) => g,
                FlockTryResult::Contended => return Ok(None),
                FlockTryResult::Err(e) => return Err(CacheError::Io(e)),
            };

            let now = now_secs();
            let (shard_names, mut scan_complete) = list_dir_names(epoch_raw)?;
            let mut entries = Vec::new();
            let mut total_bytes = 0u64;

            for shard in shard_names {
                if !is_valid_shard_name(&shard) {
                    continue;
                }
                let Ok(c_shard) = cstr_from_str(&shard) else {
                    continue;
                };
                let Ok(shard_fd) = openat_dir_nofollow(epoch_raw, &c_shard) else {
                    scan_complete = false;
                    continue;
                };
                let Ok(shard_st) = fstat_fd(shard_fd.as_raw_fd()) else {
                    scan_complete = false;
                    continue;
                };
                if check_dir_stat(&shard_st, *euid, false).is_err() {
                    continue;
                }
                let Ok((files, shard_ok)) = list_dir_names(shard_fd.as_raw_fd()) else {
                    scan_complete = false;
                    continue;
                };
                if !shard_ok {
                    scan_complete = false;
                }
                for name in files {
                    let Ok(c_name) = cstr_from_str(&name) else {
                        continue;
                    };
                    let Ok(st) = fstatat_nofollow(shard_fd.as_raw_fd(), &c_name) else {
                        continue;
                    };
                    if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
                        continue;
                    }
                    if is_valid_tmp_filename(&name) {
                        #[allow(clippy::unnecessary_cast)]
                        let mtime_secs = st.st_mtime as i64;
                        if now.saturating_sub(mtime_secs) >= STALE_TMP_AGE_SECS {
                            unsafe {
                                libc::unlinkat(shard_fd.as_raw_fd(), c_name.as_ptr(), 0);
                            }
                        }
                        continue;
                    }
                    if !is_valid_entry_filename(&shard, &name) {
                        continue;
                    }
                    let sz = st.st_size.max(0) as u64;
                    total_bytes = total_bytes.saturating_add(sz);
                    entries.push(EvictCandidate {
                        mtime_ns: stat_mtime_ns(&st),
                        shard: shard.clone(),
                        name,
                        size: sz,
                        file_id: Some(file_id_from_stat(&st)),
                    });
                }
            }

            if total_bytes <= max_bytes {
                return Ok(Some(EvictSweepResult {
                    evicted: 0,
                    remaining_bytes: total_bytes,
                    scan_complete,
                }));
            }

            entries.sort_by(|a, b| {
                a.mtime_ns
                    .cmp(&b.mtime_ns)
                    .then_with(|| a.shard.cmp(&b.shard))
                    .then_with(|| a.name.cmp(&b.name))
            });

            let target_bytes = if max_bytes >= 64 * 1024 {
                max_bytes - (max_bytes / 10)
            } else {
                max_bytes
            };

            let mut evicted = 0u64;
            for cand in entries {
                if total_bytes <= target_bytes {
                    break;
                }
                if let Some((ps, pn)) = protect {
                    if cand.shard == ps && cand.name == pn {
                        continue;
                    }
                }
                let (Ok(c_shard), Ok(c_name)) =
                    (cstr_from_str(&cand.shard), cstr_from_str(&cand.name))
                else {
                    continue;
                };
                if let Ok(shard_fd) = openat_dir_nofollow(epoch_raw, &c_shard) {
                    if let Ok(st) = fstatat_nofollow(shard_fd.as_raw_fd(), &c_name) {
                        let same_file = cand
                            .file_id
                            .is_some_and(|fid| file_id_from_stat(&st) == fid);
                        let same_mtime = stat_mtime_ns(&st) == cand.mtime_ns;
                        if (st.st_mode & libc::S_IFMT) == libc::S_IFREG && same_file && same_mtime {
                            let rc =
                                unsafe { libc::unlinkat(shard_fd.as_raw_fd(), c_name.as_ptr(), 0) };
                            if rc == 0 {
                                evicted += 1;
                                total_bytes = total_bytes.saturating_sub(cand.size);
                            }
                        }
                    }
                }
            }

            Ok(Some(EvictSweepResult {
                evicted,
                remaining_bytes: total_bytes,
                scan_complete,
            }))
        }

        pub(super) fn purge_epoch(&self) -> Result<(u64, bool), CacheError> {
            let Self::Unix { root_fd, euid, .. } = self else {
                return Ok((0, true));
            };
            let Some(epoch_raw) = self.resolve_epoch_fd(false) else {
                return Ok((0, true));
            };
            let _flock = match FreshFlockGuard::try_lock(root_fd.as_raw_fd()) {
                FlockTryResult::Acquired(g) => g,
                FlockTryResult::Contended => {
                    return Err(CacheError::Io(io::Error::new(
                        io::ErrorKind::WouldBlock,
                        "cache purge contended by another maintenance lock",
                    )));
                }
                FlockTryResult::Err(e) => return Err(CacheError::Io(e)),
            };

            let now = now_secs();
            let (shards, mut complete) = list_dir_names(epoch_raw)?;
            let mut removed = 0u64;
            for shard in shards {
                if !is_valid_shard_name(&shard) {
                    continue;
                }
                let Ok(c_shard) = cstr_from_str(&shard) else {
                    continue;
                };
                let Ok(shard_fd) = openat_dir_nofollow(epoch_raw, &c_shard) else {
                    complete = false;
                    continue;
                };
                let Ok(shard_st) = fstat_fd(shard_fd.as_raw_fd()) else {
                    complete = false;
                    continue;
                };
                if check_dir_stat(&shard_st, *euid, false).is_err() {
                    continue;
                }
                let Ok((files, shard_ok)) = list_dir_names(shard_fd.as_raw_fd()) else {
                    complete = false;
                    continue;
                };
                if !shard_ok {
                    complete = false;
                }
                for name in files {
                    let is_entry = is_valid_entry_filename(&shard, &name);
                    let is_tmp = !is_entry && is_valid_tmp_filename(&name);
                    if !is_entry && !is_tmp {
                        continue;
                    }
                    let Ok(c_name) = cstr_from_str(&name) else {
                        continue;
                    };
                    let Ok(st) = fstatat_nofollow(shard_fd.as_raw_fd(), &c_name) else {
                        continue;
                    };
                    if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
                        continue;
                    }
                    if is_tmp {
                        // Never unlink active in-flight temp files from concurrent writers.
                        #[allow(clippy::unnecessary_cast)]
                        let mtime_secs = st.st_mtime as i64;
                        if now.saturating_sub(mtime_secs) < STALE_TMP_AGE_SECS {
                            complete = false;
                            continue;
                        }
                    }
                    if unsafe { libc::unlinkat(shard_fd.as_raw_fd(), c_name.as_ptr(), 0) } == 0 {
                        removed += 1;
                    } else {
                        complete = false;
                    }
                }
            }
            Ok((removed, complete))
        }
    }
}

#[cfg(unix)]
use unix_impl::PlatformBackend;

// ---------------------------------------------------------------------------
// Portable non-Unix (Windows) fallback implementation
// ---------------------------------------------------------------------------
#[cfg(not(unix))]
mod fallback_impl {
    use super::*;
    use std::fs::{self, OpenOptions};
    use std::io::{Read, Write};
    use std::time::{SystemTime, UNIX_EPOCH};

    pub(super) enum PlatformBackend {
        Disabled,
        Std { epoch_dir: PathBuf },
    }

    fn mtime_ns(meta: &fs::Metadata) -> i128 {
        meta.modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as i128)
            .unwrap_or(0)
    }

    impl PlatformBackend {
        pub(super) fn open(dir: &Path, mode: CacheMode) -> Result<Self, CacheError> {
            let epoch_dir = dir.join(epoch_dir_name());
            if mode == CacheMode::ReadWrite {
                fs::create_dir_all(&epoch_dir)?;
            } else {
                let meta = fs::symlink_metadata(dir)?;
                if !meta.file_type().is_dir() {
                    return Err(CacheError::UnsafePath(
                        "cache root is not a real directory".to_string(),
                    ));
                }
            }
            Ok(Self::Std { epoch_dir })
        }

        pub(super) fn read_entry(
            &self,
            shard: &str,
            fname: &str,
            mode: CacheMode,
            max_entry_bytes: usize,
            touch_interval_secs: u64,
        ) -> ReadOutcome {
            let Self::Std { epoch_dir } = self else {
                return ReadOutcome::Miss;
            };
            let path = epoch_dir.join(shard).join(fname);
            let meta = match fs::symlink_metadata(&path) {
                Ok(m) => m,
                Err(e) if e.kind() == io::ErrorKind::NotFound => return ReadOutcome::Miss,
                Err(_) => return ReadOutcome::IoError,
            };
            if !meta.file_type().is_file() {
                return ReadOutcome::CorruptOrUnsafe(None);
            }
            if meta.len() < ENVELOPE_HEADER_LEN as u64 {
                return ReadOutcome::CorruptOrUnsafe(Some(FileIdentity { dev: 0, ino: 0 }));
            }
            if meta.len() > max_entry_bytes as u64 {
                return ReadOutcome::TooLarge;
            }
            let Ok(mut f) = fs::File::open(&path) else {
                return ReadOutcome::IoError;
            };
            let mut buf = Vec::with_capacity(meta.len() as usize);
            if f.read_to_end(&mut buf).is_err() {
                return ReadOutcome::IoError;
            }
            if buf.len() != meta.len() as usize {
                return ReadOutcome::CorruptOrUnsafe(Some(FileIdentity { dev: 0, ino: 0 }));
            }
            if mode == CacheMode::ReadWrite {
                let now = SystemTime::now();
                let should_touch = touch_interval_secs == 0
                    || meta
                        .modified()
                        .ok()
                        .and_then(|m| now.duration_since(m).ok())
                        .is_some_and(|d| d.as_secs() >= touch_interval_secs);
                if should_touch {
                    if let Ok(wf) = OpenOptions::new().write(true).open(&path) {
                        let _ = wf.set_modified(now);
                    }
                }
            }
            ReadOutcome::Hit {
                data: buf,
                file_id: Some(FileIdentity { dev: 0, ino: 0 }),
            }
        }

        pub(super) fn try_unlink_matching_regular(
            &self,
            shard: &str,
            fname: &str,
            _expected: FileIdentity,
        ) {
            let Self::Std { epoch_dir } = self else {
                return;
            };
            let path = epoch_dir.join(shard).join(fname);
            if let Ok(meta) = fs::symlink_metadata(&path) {
                if meta.file_type().is_file() {
                    let _ = fs::remove_file(&path);
                }
            }
        }

        pub(super) fn write_entry_atomic(
            &self,
            shard: &str,
            fname: &str,
            data: &[u8],
            seq: u64,
            fsync_writes: bool,
        ) -> Result<(), CacheError> {
            let Self::Std { epoch_dir } = self else {
                return Err(CacheError::InvalidConfig(
                    "cache not opened for writing".to_string(),
                ));
            };
            let shard_dir = epoch_dir.join(shard);
            fs::create_dir_all(&shard_dir)?;
            let final_path = shard_dir.join(fname);
            if let Ok(meta) = fs::symlink_metadata(&final_path) {
                if !meta.file_type().is_file() {
                    return Err(CacheError::UnsafePath(
                        "refusing to overwrite non-regular cache entry".to_string(),
                    ));
                }
            }
            let prefix = &fname[..fname.len().min(16)];
            let pid = std::process::id();
            let mut opened = None;
            for attempt in 0..8u32 {
                let tmp_name = format!(".tmp.{prefix}.{pid}.{seq}.{attempt}");
                let tmp_path = shard_dir.join(tmp_name);
                match OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&tmp_path)
                {
                    Ok(f) => {
                        opened = Some((f, tmp_path));
                        break;
                    }
                    Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(e) => return Err(CacheError::Io(e)),
                }
            }
            let (mut f, tmp_path) = opened.ok_or_else(|| {
                CacheError::Io(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "failed to allocate unique temp cache filename",
                ))
            })?;
            let res = (|| -> io::Result<()> {
                f.write_all(data)?;
                if fsync_writes {
                    f.sync_all()?;
                }
                drop(f);
                if let Err(err) = fs::rename(&tmp_path, &final_path) {
                    // On Windows, fs::rename may fail if the destination already exists.
                    if err.kind() == io::ErrorKind::AlreadyExists
                        || err.kind() == io::ErrorKind::PermissionDenied
                    {
                        if let Ok(meta) = fs::symlink_metadata(&final_path) {
                            if meta.file_type().is_file() {
                                let _ = fs::remove_file(&final_path);
                                fs::rename(&tmp_path, &final_path)?;
                                return Ok(());
                            }
                        }
                    }
                    return Err(err);
                }
                Ok(())
            })();
            if res.is_err() {
                let _ = fs::remove_file(&tmp_path);
            }
            res.map_err(CacheError::Io)
        }

        pub(super) fn evict_to_budget(
            &self,
            max_bytes: u64,
            protect: Option<(&str, &str)>,
        ) -> Result<Option<EvictSweepResult>, CacheError> {
            let Self::Std { epoch_dir } = self else {
                return Ok(None);
            };
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            let mut entries = Vec::new();
            let mut total_bytes = 0u64;
            let Ok(rd) = fs::read_dir(epoch_dir) else {
                return Ok(None);
            };
            for ent in rd.flatten() {
                let shard = ent.file_name().to_string_lossy().into_owned();
                if !is_valid_shard_name(&shard) {
                    continue;
                }
                let Ok(srd) = fs::read_dir(ent.path()) else {
                    continue;
                };
                for fent in srd.flatten() {
                    let name = fent.file_name().to_string_lossy().into_owned();
                    let Ok(meta) = fs::symlink_metadata(fent.path()) else {
                        continue;
                    };
                    if !meta.file_type().is_file() {
                        continue;
                    }
                    if is_valid_tmp_filename(&name) {
                        let m_secs = (mtime_ns(&meta) / 1_000_000_000) as i64;
                        if now.saturating_sub(m_secs) >= STALE_TMP_AGE_SECS {
                            let _ = fs::remove_file(fent.path());
                        }
                        continue;
                    }
                    if !is_valid_entry_filename(&shard, &name) {
                        continue;
                    }
                    let sz = meta.len();
                    total_bytes = total_bytes.saturating_add(sz);
                    entries.push(EvictCandidate {
                        mtime_ns: mtime_ns(&meta),
                        shard: shard.clone(),
                        name,
                        size: sz,
                        file_id: None,
                    });
                }
            }
            if total_bytes <= max_bytes {
                return Ok(Some(EvictSweepResult {
                    evicted: 0,
                    remaining_bytes: total_bytes,
                    scan_complete: true,
                }));
            }
            entries.sort_by(|a, b| {
                a.mtime_ns
                    .cmp(&b.mtime_ns)
                    .then_with(|| a.shard.cmp(&b.shard))
                    .then_with(|| a.name.cmp(&b.name))
            });
            let target_bytes = if max_bytes >= 64 * 1024 {
                max_bytes - (max_bytes / 10)
            } else {
                max_bytes
            };
            let mut evicted = 0u64;
            for cand in entries {
                if total_bytes <= target_bytes {
                    break;
                }
                if let Some((ps, pn)) = protect {
                    if cand.shard == ps && cand.name == pn {
                        continue;
                    }
                }
                if fs::remove_file(epoch_dir.join(&cand.shard).join(&cand.name)).is_ok() {
                    evicted += 1;
                    total_bytes = total_bytes.saturating_sub(cand.size);
                }
            }
            Ok(Some(EvictSweepResult {
                evicted,
                remaining_bytes: total_bytes,
                scan_complete: true,
            }))
        }

        pub(super) fn purge_epoch(&self) -> Result<(u64, bool), CacheError> {
            let Self::Std { epoch_dir } = self else {
                return Ok((0, true));
            };
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            let mut removed = 0u64;
            let mut complete = true;
            if let Ok(rd) = fs::read_dir(epoch_dir) {
                for ent in rd.flatten() {
                    let shard = ent.file_name().to_string_lossy().into_owned();
                    if !is_valid_shard_name(&shard) {
                        continue;
                    }
                    if let Ok(srd) = fs::read_dir(ent.path()) {
                        for fent in srd.flatten() {
                            let name = fent.file_name().to_string_lossy().into_owned();
                            let is_entry = is_valid_entry_filename(&shard, &name);
                            let is_tmp = !is_entry && is_valid_tmp_filename(&name);
                            if !is_entry && !is_tmp {
                                continue;
                            }
                            if let Ok(meta) = fs::symlink_metadata(fent.path()) {
                                if !meta.file_type().is_file() {
                                    continue;
                                }
                                if is_tmp {
                                    let m_secs = (mtime_ns(&meta) / 1_000_000_000) as i64;
                                    if now.saturating_sub(m_secs) < STALE_TMP_AGE_SECS {
                                        complete = false;
                                        continue;
                                    }
                                }
                                if fs::remove_file(fent.path()).is_ok() {
                                    removed += 1;
                                } else {
                                    complete = false;
                                }
                            }
                        }
                    }
                }
            }
            Ok((removed, complete))
        }
    }
}

#[cfg(not(unix))]
use fallback_impl::PlatformBackend;
