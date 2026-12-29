// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use air2_cache::{
    default_compiler_version, encode_envelope, hash_input_bytes, resolve_cache_config_with_values,
    CacheConfig, CacheError, CacheKey, CacheKeyInput, CacheMode, CachedArtifact,
    CachedGraphicsInfo, CachedTgSlot, CompileCacheOptions, DiskCache, PutOutcome,
    AIR2_CACHE_SCHEMA_VERSION, ENVELOPE_HEADER_LEN,
};
use air2_core::{
    MetallibArchive, TargetCaps, TargetProfile, INPUT_METALLIB, TARGET_SPIRV, TARGET_WGSL,
};
use air2_naga::CompileOptions;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let base = std::env::temp_dir();
        let pid = std::process::id();
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!("air2-cache-test-{tag}-{pid}-{seq}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
        }
        Self { path: dir }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = restore_writable_recursive(&self.path);
            let _ = fs::set_permissions(&self.path, fs::Permissions::from_mode(0o700));
        }
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[cfg(unix)]
fn restore_writable_recursive(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_dir() {
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
        if let Ok(rd) = fs::read_dir(path) {
            for ent in rd.flatten() {
                let _ = restore_writable_recursive(&ent.path());
            }
        }
    } else if meta.file_type().is_file() {
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

fn make_spirv_artifact(seed: u32, payload_words: usize) -> CachedArtifact {
    let mut words = Vec::with_capacity(5 + payload_words);
    words.push(0x0723_0203u32);
    words.push(0x0001_0600u32);
    words.push(seed);
    words.push(64);
    words.push(0);
    for i in 0..payload_words {
        words.push(seed.wrapping_mul(31).wrapping_add(i as u32));
    }
    let mut bytecode = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytecode.extend_from_slice(&w.to_le_bytes());
    }
    CachedArtifact {
        target_format: TARGET_SPIRV,
        binding_mask: 0x03 | ((seed & 0x0f) << 4),
        readonly_mask: 0x01,
        workgroup_size: [0, 0, 0],
        entry_point: format!("kernel_{seed}"),
        bytecode,
        graphics_info: Some(CachedGraphicsInfo {
            fn_type: 2,
            bind_group: 0,
            texture_mask: 0x3,
            sampler_mask: 0x1,
            vertex_input_mask: 0,
            color_output_mask: 0,
            varying_count: 0,
            writes_depth: false,
            early_fragment_tests: false,
            writes_stencil: false,
            uses_layer: false,
            immediate_slot: 2,
            immediate_size: 32,
            accel_struct_mask: 0,
            color_input_mask: 0,
            num_tg_slots: 1,
            tg_slot_mask: 1,
            push_ssbo_mask: 0x03,
            shader_flags: 0x01,
        }),
        tg_slots: vec![CachedTgSlot {
            slot: 0,
            elem_size: 4,
            elem_align: 4,
            alloc_bytes: 2048,
            atomic: false,
        }],
    }
}

fn key_for_seed(seed: u32) -> CacheKey {
    let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    let data = seed.to_le_bytes();
    let ep = format!("kernel_{seed}");
    let ver = default_compiler_version(false);
    CacheKeyInput::from_input_bytes(
        &data,
        INPUT_METALLIB,
        &ep,
        TARGET_SPIRV,
        &caps,
        &ver,
        CompileCacheOptions::default(),
    )
    .compute_key()
}

fn entry_path(root: &Path, key: &CacheKey) -> PathBuf {
    let hex = key.to_hex();
    root.join(format!("v{AIR2_CACHE_SCHEMA_VERSION}"))
        .join(&hex[0..2])
        .join(format!("{hex}.a2c"))
}

fn count_tmp_files(root: &Path) -> usize {
    let epoch = root.join(format!("v{AIR2_CACHE_SCHEMA_VERSION}"));
    let Ok(rd) = fs::read_dir(&epoch) else {
        return 0;
    };
    let mut n = 0;
    for shard in rd.flatten() {
        if let Ok(srd) = fs::read_dir(shard.path()) {
            for f in srd.flatten() {
                if f.file_name().to_string_lossy().starts_with(".tmp.") {
                    n += 1;
                }
            }
        }
    }
    n
}

fn total_a2c_bytes(root: &Path) -> u64 {
    let epoch = root.join(format!("v{AIR2_CACHE_SCHEMA_VERSION}"));
    let Ok(rd) = fs::read_dir(&epoch) else {
        return 0;
    };
    let mut total = 0u64;
    for shard in rd.flatten() {
        if let Ok(srd) = fs::read_dir(shard.path()) {
            for f in srd.flatten() {
                if f.file_name().to_string_lossy().ends_with(".a2c") {
                    if let Ok(m) = fs::symlink_metadata(f.path()) {
                        total += m.len();
                    }
                }
            }
        }
    }
    total
}

#[test]
fn off_mode_performs_zero_filesystem_io_and_env_killswitch() {
    let nonexistent = std::env::temp_dir().join(format!(
        "air2-cache-must-never-exist-{}-{}",
        std::process::id(),
        TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&nonexistent);

    let mut cfg = CacheConfig::disabled();
    cfg.dir = nonexistent.clone();
    let cache = DiskCache::open(cfg).expect("Off mode must always succeed without touching disk");
    assert_eq!(cache.mode(), CacheMode::Off);
    assert!(!cache.is_enabled());
    assert!(!nonexistent.exists(), "Off mode must not create directory");

    let key = key_for_seed(42);
    let art = make_spirv_artifact(42, 32);
    assert_eq!(cache.get(&key).unwrap(), None);
    assert_eq!(cache.put(&key, &art).unwrap(), PutOutcome::Disabled);
    assert_eq!(cache.purge().unwrap(), 0);
    assert!(!nonexistent.exists(), "Off mode must never touch disk on get/put/purge");
    assert_eq!(cache.stats(), Default::default());

    // Env resolution kill-switch precedence.
    let cfg_unset = resolve_cache_config_with_values(None, None, None, None, Some("/tmp/xdg"), Some("/tmp/home")).unwrap();
    assert_eq!(cfg_unset.mode, CacheMode::Off);

    let cfg_kill = resolve_cache_config_with_values(
        None,
        Some("/tmp/should-not-enable"),
        Some("off"),
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(cfg_kill.mode, CacheMode::Off);

    let cfg_kill_0 = resolve_cache_config_with_values(
        None,
        None,
        Some("0"),
        Some("/tmp/should-not-enable"),
        None,
        None,
    )
    .unwrap();
    assert_eq!(cfg_kill_0.mode, CacheMode::Off);

    let cfg_dir_none = resolve_cache_config_with_values(
        Some(CacheMode::ReadWrite),
        Some("none"),
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(cfg_dir_none.mode, CacheMode::Off);

    let cfg_ro = resolve_cache_config_with_values(
        None,
        None,
        Some("ro"),
        None,
        Some("/tmp/test-xdg"),
        None,
    )
    .unwrap();
    assert_eq!(cfg_ro.mode, CacheMode::ReadOnly);
    assert_eq!(cfg_ro.dir, PathBuf::from("/tmp/test-xdg/kido/air-cache"));

    let cfg_dir_default_rw = resolve_cache_config_with_values(
        None,
        None,
        None,
        Some("/tmp/custom-air-cache"),
        None,
        None,
    )
    .unwrap();
    assert_eq!(cfg_dir_default_rw.mode, CacheMode::ReadWrite);
    assert_eq!(cfg_dir_default_rw.dir, PathBuf::from("/tmp/custom-air-cache"));
}

#[test]
fn read_only_golden_cache_serves_hits_without_any_writes() {
    let tmp = TempDirGuard::new("readonly");
    let cache_dir = tmp.path().join("golden");

    let rw = DiskCache::open(CacheConfig::read_write(&cache_dir)).unwrap();
    let key1 = key_for_seed(1);
    let art1 = make_spirv_artifact(1, 64);
    assert_eq!(rw.put(&key1, &art1).unwrap(), PutOutcome::Stored);
    drop(rw);

    // Lock the entire golden cache directory read-only (simulating Landlock / RO bind mount).
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let ep = entry_path(&cache_dir, &key1);
        fs::set_permissions(&ep, fs::Permissions::from_mode(0o444)).unwrap();
        fs::set_permissions(ep.parent().unwrap(), fs::Permissions::from_mode(0o555)).unwrap();
        fs::set_permissions(
            cache_dir.join(format!("v{AIR2_CACHE_SCHEMA_VERSION}")),
            fs::Permissions::from_mode(0o555),
        )
        .unwrap();
        fs::set_permissions(&cache_dir, fs::Permissions::from_mode(0o555)).unwrap();
    }

    let ro = DiskCache::open(CacheConfig::read_only(&cache_dir)).unwrap();
    assert_eq!(ro.mode(), CacheMode::ReadOnly);
    let hit = ro.get(&key1).unwrap().expect("expected golden cache hit");
    assert_eq!(hit, art1);

    let key2 = key_for_seed(2);
    let art2 = make_spirv_artifact(2, 64);
    assert_eq!(ro.get(&key2).unwrap(), None);
    assert_eq!(ro.put(&key2, &art2).unwrap(), PutOutcome::ReadOnlySkipped);
    assert_eq!(ro.purge().unwrap(), 0);

    let st = ro.stats();
    assert_eq!(st.hits, 1);
    assert_eq!(st.misses, 1);
    assert_eq!(st.puts, 0);
    assert_eq!(st.io_errors, 0);

    // Empty read-only directory (no v1/ epoch subdir yet) opens cleanly and returns misses.
    let empty_dir = tmp.path().join("empty-ro");
    fs::create_dir(&empty_dir).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&empty_dir, fs::Permissions::from_mode(0o555)).unwrap();
    }
    let ro_empty = DiskCache::open(CacheConfig::read_only(&empty_dir)).unwrap();
    assert_eq!(ro_empty.get(&key1).unwrap(), None);
    assert_eq!(ro_empty.stats().misses, 1);
}

#[test]
fn corruption_key_poisoning_truncation_self_heals_and_falls_back() {
    let tmp = TempDirGuard::new("corrupt");
    let cache_dir = tmp.path().join("cache");
    let cache = DiskCache::open(CacheConfig::read_write(&cache_dir)).unwrap();

    let key_a = key_for_seed(10);
    let art_a = make_spirv_artifact(10, 48);
    let key_b = key_for_seed(11);
    let art_b = make_spirv_artifact(11, 48);

    // 1. Payload bit flip -> rejected, corruption counted, self-healed (unlinked).
    cache.put(&key_a, &art_a).unwrap();
    let path_a = entry_path(&cache_dir, &key_a);
    let mut raw = fs::read(&path_a).unwrap();
    *raw.last_mut().unwrap() ^= 0x80;
    fs::write(&path_a, &raw).unwrap();
    assert_eq!(cache.get(&key_a).unwrap(), None);
    assert!(!path_a.exists(), "ReadWrite mode should self-heal corrupt entry");

    // 2. Truncated file -> rejected and self-healed.
    cache.put(&key_a, &art_a).unwrap();
    let raw = fs::read(&path_a).unwrap();
    fs::write(&path_a, &raw[..ENVELOPE_HEADER_LEN - 4]).unwrap();
    assert_eq!(cache.get(&key_a).unwrap(), None);
    assert!(!path_a.exists());

    // 3. Key poisoning: copy valid signed entry B into entry A's path -> key digest mismatch!
    cache.put(&key_b, &art_b).unwrap();
    let path_b = entry_path(&cache_dir, &key_b);
    fs::create_dir_all(path_a.parent().unwrap()).unwrap();
    fs::copy(&path_b, &path_a).unwrap();
    assert_eq!(cache.get(&key_a).unwrap(), None);
    assert!(!path_a.exists(), "key-poisoned file must be unlinked in ReadWrite mode");

    // 4. ReadOnly mode MUST reject corruption without unlinking.
    let ro_key = key_for_seed(12);
    let ro_art = make_spirv_artifact(12, 32);
    cache.put(&ro_key, &ro_art).unwrap();
    let ro_path = entry_path(&cache_dir, &ro_key);
    let mut raw_ro = fs::read(&ro_path).unwrap();
    raw_ro[0] = b'X';
    fs::write(&ro_path, &raw_ro).unwrap();

    let ro = DiskCache::open(CacheConfig::read_only(&cache_dir)).unwrap();
    assert_eq!(ro.get(&ro_key).unwrap(), None);
    assert_eq!(ro.stats().corruptions, 1);
    assert!(ro_path.exists(), "ReadOnly mode must not unlink files");

    assert!(cache.stats().corruptions >= 3);
}

#[cfg(unix)]
#[test]
fn symlink_fifo_world_writable_and_oversize_security_checks() {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{symlink, PermissionsExt};

    let tmp = TempDirGuard::new("security");

    // 1. Relative and '..' paths rejected.
    assert!(matches!(
        DiskCache::open(CacheConfig::read_write("relative/air2-cache")),
        Err(CacheError::UnsafePath(_))
    ));
    assert!(matches!(
        DiskCache::open(CacheConfig::read_write(tmp.path().join("a/../b"))),
        Err(CacheError::UnsafePath(_))
    ));

    // 2. Root symlink rejected.
    let real_root = tmp.path().join("real_root");
    let link_root = tmp.path().join("link_root");
    fs::create_dir(&real_root).unwrap();
    symlink(&real_root, &link_root).unwrap();
    assert!(matches!(
        DiskCache::open(CacheConfig::read_write(&link_root)),
        Err(CacheError::UnsafePath(_))
    ));
    assert!(matches!(
        DiskCache::open(CacheConfig::read_only(&link_root)),
        Err(CacheError::UnsafePath(_))
    ));

    // 3. World-writable root rejected (and open_or_bypass degrades safely to Off).
    let ww_root = tmp.path().join("ww_root");
    fs::create_dir(&ww_root).unwrap();
    fs::set_permissions(&ww_root, fs::Permissions::from_mode(0o777)).unwrap();
    assert!(matches!(
        DiskCache::open(CacheConfig::read_write(&ww_root)),
        Err(CacheError::UnsafePath(_))
    ));
    let degraded = DiskCache::open_or_bypass(CacheConfig::read_write(&ww_root));
    assert_eq!(degraded.mode(), CacheMode::Off);

    // 4. Entry symlink rejected on both get (O_NOFOLLOW) and put.
    let cache_dir = tmp.path().join("sec_cache");
    let mut cfg = CacheConfig::read_write(&cache_dir);
    cfg.max_entry_bytes = 4096;
    let cache = DiskCache::open(cfg).unwrap();

    let key_legit = key_for_seed(100);
    let art_legit = make_spirv_artifact(100, 16);
    cache.put(&key_legit, &art_legit).unwrap();
    let legit_path = entry_path(&cache_dir, &key_legit);

    let key_link = key_for_seed(101);
    let art_link = make_spirv_artifact(101, 16);
    let link_path = entry_path(&cache_dir, &key_link);
    fs::create_dir_all(link_path.parent().unwrap()).unwrap();
    symlink(&legit_path, &link_path).unwrap();

    assert_eq!(cache.get(&key_link).unwrap(), None);
    assert!(matches!(
        cache.put(&key_link, &art_link),
        Err(CacheError::UnsafePath(_))
    ));
    assert!(link_path.symlink_metadata().unwrap().file_type().is_symlink());

    // 5. Named FIFO at entry path must NOT block (O_NONBLOCK + !S_ISREG).
    let key_fifo = key_for_seed(102);
    let fifo_path = entry_path(&cache_dir, &key_fifo);
    fs::create_dir_all(fifo_path.parent().unwrap()).unwrap();
    let c_fifo = CString::new(fifo_path.as_os_str().as_bytes()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) }, 0);
    assert_eq!(cache.get(&key_fifo).unwrap(), None);

    // 6. World-writable entry file rejected.
    let key_wwf = key_for_seed(103);
    let art_wwf = make_spirv_artifact(103, 16);
    cache.put(&key_wwf, &art_wwf).unwrap();
    let wwf_path = entry_path(&cache_dir, &key_wwf);
    fs::set_permissions(&wwf_path, fs::Permissions::from_mode(0o666)).unwrap();
    assert_eq!(cache.get(&key_wwf).unwrap(), None);

    // 7. Oversize entry skipped on put, and oversized on-disk file rejected before allocation.
    let key_big = key_for_seed(104);
    let big_art = make_spirv_artifact(104, 2048); // > 8 KiB > 4 KiB cap
    assert_eq!(cache.put(&key_big, &big_art).unwrap(), PutOutcome::SkippedTooLarge);
    let big_raw = encode_envelope(&key_big, &big_art, 65536).unwrap();
    let big_path = entry_path(&cache_dir, &key_big);
    fs::create_dir_all(big_path.parent().unwrap()).unwrap();
    fs::write(&big_path, &big_raw).unwrap();
    assert_eq!(cache.get(&key_big).unwrap(), None);
}

#[test]
fn bounded_budget_evicts_oldest_deterministically() {
    let tmp = TempDirGuard::new("evict");
    let cache_dir = tmp.path().join("bounded");

    let mut cfg = CacheConfig::read_write(&cache_dir);
    cfg.max_bytes = 12 * 1024; // 12 KiB tight budget
    cfg.fsync_writes = false;
    cfg.touch_interval_secs = 0; // always update mtime on hit
    let cache = DiskCache::open(cfg).unwrap();

    // Each artifact is ~2.2 KiB encoded -> budget holds ~5 entries.
    let k0 = key_for_seed(0);
    let a0 = make_spirv_artifact(0, 500);
    assert_eq!(cache.put(&k0, &a0).unwrap(), PutOutcome::Stored);

    for seed in 1..=8u32 {
        thread::sleep(Duration::from_millis(12));
        if seed == 5 {
            // Refresh entry 0 mtime so it becomes hotter than entries 1..4.
            assert_eq!(cache.get(&k0).unwrap(), Some(a0.clone()));
            thread::sleep(Duration::from_millis(12));
        }
        let k = key_for_seed(seed);
        let a = make_spirv_artifact(seed, 500);
        assert_eq!(cache.put(&k, &a).unwrap(), PutOutcome::Stored);
    }

    let disk_bytes = total_a2c_bytes(&cache_dir);
    assert!(
        disk_bytes <= 12 * 1024,
        "disk usage {disk_bytes} exceeded 12 KiB budget"
    );
    assert!(cache.stats().evictions >= 3);
    // Entry 1 (oldest untouched) must have been evicted; entry 8 (newest) and entry 0 (refreshed) survive.
    assert_eq!(cache.get(&key_for_seed(1)).unwrap(), None);
    assert!(cache.get(&key_for_seed(8)).unwrap().is_some());
    assert!(cache.get(&k0).unwrap().is_some());
    assert_eq!(count_tmp_files(&cache_dir), 0);

    // Purge cleans epoch entries while leaving external files untouched.
    let sentinel = cache_dir.join("keep-me.txt");
    fs::write(&sentinel, b"unrelated").unwrap();
    let purged = cache.purge().unwrap();
    assert!(purged >= 2);
    assert_eq!(total_a2c_bytes(&cache_dir), 0);
    assert!(sentinel.exists());
}

#[test]
fn concurrent_16_threads_read_write_stress() {
    let tmp = TempDirGuard::new("stress16");
    let cache_dir = tmp.path().join("concurrent");

    let mut cfg = CacheConfig::read_write(&cache_dir);
    cfg.max_bytes = 512 * 1024;
    cfg.fsync_writes = false;
    let cache = Arc::new(DiskCache::open(cfg).unwrap());

    let keys: Arc<Vec<(CacheKey, CachedArtifact)>> = Arc::new(
        (0..24u32)
            .map(|i| (key_for_seed(1000 + i), make_spirv_artifact(1000 + i, 128 + (i as usize * 16))))
            .collect(),
    );

    let threads = 16usize;
    let barrier = Arc::new(Barrier::new(threads));
    let mut handles = Vec::with_capacity(threads);

    for tid in 0..threads {
        let cache = Arc::clone(&cache);
        let keys = Arc::clone(&keys);
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            barrier.wait();
            for iter in 0..40usize {
                let idx = (tid * 7 + iter * 3) % keys.len();
                let (ref key, ref expected) = keys[idx];
                if (tid + iter) % 3 == 0 {
                    let res = cache.put(key, expected).expect("concurrent put failed");
                    assert_eq!(res, PutOutcome::Stored);
                } else if let Some(got) = cache.get(key).expect("concurrent get failed") {
                    assert_eq!(&got, expected, "partial or corrupted artifact observed!");
                }
            }
        }));
    }

    for h in handles {
        h.join().expect("worker thread panicked");
    }

    let st = cache.stats();
    assert!(st.puts > 0);
    assert!(st.hits > 0);
    assert_eq!(st.corruptions, 0, "concurrent stress must produce zero corruptions");
    assert_eq!(st.io_errors, 0, "concurrent stress must produce zero IO errors");
    assert_eq!(count_tmp_files(&cache_dir), 0, "zero leaked temp files allowed");
}

#[test]
fn real_apple_metallib_cold_vs_warm_spirv_and_wgsl() {
    let fixtures_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../air2-naga/tests/fixtures");
    let kernels_path = fixtures_dir.join("real_apple_kernels.metallib");
    let graphics_path = fixtures_dir.join("real_graphics_shaders.metallib");
    let kernels_bytes = fs::read(&kernels_path).expect("read real_apple_kernels.metallib");
    let graphics_bytes = fs::read(&graphics_path).expect("read real_graphics_shaders.metallib");

    let k_archive = MetallibArchive::parse(&kernels_bytes).expect("parse kernels metallib");
    let g_archive = MetallibArchive::parse(&graphics_bytes).expect("parse graphics metallib");

    let tmp = TempDirGuard::new("real-bench");
    let cache = DiskCache::open(CacheConfig::read_write(tmp.path().join("air-cache"))).unwrap();

    let vk_caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    let wg_caps = TargetCaps::from_profile(TargetProfile::WebGpu);
    let ver = default_compiler_version(false);
    let empty_fc = BTreeMap::new();

    let k_digest = hash_input_bytes(&kernels_bytes);
    let g_digest = hash_input_bytes(&graphics_bytes);

    let mut cold_us = Vec::new();
    let mut warm_us = Vec::new();
    let mut compiled_count = 0usize;

    // Compile up to 12 real compute kernels -> SPIR-V AND WGSL, testing cold miss + warm hit.
    for mf in k_archive.functions.iter().take(12) {
        let mut opts_spv = CompileOptions::default();
        opts_spv.apply_spirv_target_caps(&vk_caps);
        let Ok(spv_out) = air2_naga::compile_metallib_shader_to_spirv(
            &kernels_bytes,
            mf.name,
            None,
            &opts_spv,
        ) else {
            continue;
        };
        let spv_key = CacheKeyInput {
            input_digest: k_digest,
            input_format: INPUT_METALLIB,
            entry_point: mf.name,
            target_backend: TARGET_SPIRV,
            target_caps: &vk_caps,
            compiler_version: &ver,
            options: CompileCacheOptions {
                function_constants: &empty_fc,
                ..CompileCacheOptions::default()
            },
        }
        .compute_key();

        let t0 = Instant::now();
        assert!(cache.get(&spv_key).unwrap().is_none());
        let spv_compiled = air2_naga::compile_metallib_shader_to_spirv(
            &kernels_bytes,
            mf.name,
            None,
            &opts_spv,
        )
        .unwrap();
        let art = CachedArtifact {
            target_format: TARGET_SPIRV,
            binding_mask: spv_compiled.binding_mask(),
            readonly_mask: spv_compiled.readonly_mask(),
            workgroup_size: spv_compiled.workgroup_size,
            entry_point: spv_compiled.entry_point.clone(),
            bytecode: spv_compiled.to_bytes(),
            graphics_info: Some(CachedGraphicsInfo {
                fn_type: spv_compiled.graphics.stage.to_fn_type(),
                bind_group: spv_compiled.graphics.bind_group,
                texture_mask: spv_compiled.graphics.texture_mask(),
                sampler_mask: spv_compiled.graphics.sampler_mask(),
                vertex_input_mask: spv_compiled.graphics.vertex_input_mask(),
                color_output_mask: spv_compiled.graphics.color_output_mask(),
                varying_count: spv_compiled.graphics.varyings.len() as u32,
                writes_depth: spv_compiled.graphics.writes_depth,
                early_fragment_tests: spv_compiled.graphics.early_fragment_tests,
                writes_stencil: spv_compiled.graphics.writes_stencil,
                uses_layer: spv_compiled.graphics.uses_layer,
                immediate_slot: spv_compiled.immediate_buffer.map_or(0, |b| b.slot),
                immediate_size: spv_compiled.immediate_buffer.map_or(0, |b| b.size_bytes),
                accel_struct_mask: spv_compiled.graphics.accel_struct_mask(),
                color_input_mask: spv_compiled.graphics.color_input_mask(),
                num_tg_slots: spv_compiled.tg_slots.len() as u32,
                tg_slot_mask: spv_compiled
                    .tg_slots
                    .iter()
                    .fold(0u32, |m, s| m | (1u32 << s.slot)),
                push_ssbo_mask: 0,
                shader_flags: 0,
            }),
            tg_slots: spv_compiled
                .tg_slots
                .iter()
                .map(|s| CachedTgSlot {
                    slot: s.slot,
                    elem_size: s.elem_size,
                    elem_align: s.elem_align,
                    alloc_bytes: s.alloc_bytes,
                    atomic: s.atomic,
                })
                .collect(),
        };
        cache.put(&spv_key, &art).unwrap();
        cold_us.push(t0.elapsed().as_micros());

        let tw = Instant::now();
        let hit = cache.get(&spv_key).unwrap().expect("expected SPIR-V warm hit");
        warm_us.push(tw.elapsed().as_micros());
        assert_eq!(hit.bytecode, spv_out.to_bytes());
        assert_eq!(hit, art);
        compiled_count += 1;

        // Also verify WGSL target for the same kernel never collides with SPIR-V!
        let wg_opts = CompileOptions::default();
        if let Ok(wg_out) =
            air2_naga::compile_metallib_kernel_to_wgsl(&kernels_bytes, mf.name, &wg_opts)
        {
            let wg_key = CacheKeyInput {
                input_digest: k_digest,
                input_format: INPUT_METALLIB,
                entry_point: mf.name,
                target_backend: TARGET_WGSL,
                target_caps: &wg_caps,
                compiler_version: &ver,
                options: CompileCacheOptions::default(),
            }
            .compute_key();
            assert_ne!(spv_key, wg_key);
            let wg_art = CachedArtifact {
                target_format: TARGET_WGSL,
                binding_mask: wg_out.binding_mask(),
                readonly_mask: wg_out.readonly_mask(),
                workgroup_size: wg_out.workgroup_size,
                entry_point: wg_out.entry_point.clone(),
                bytecode: wg_out.wgsl.into_bytes(),
                graphics_info: None,
                tg_slots: Vec::new(),
            };
            cache.put(&wg_key, &wg_art).unwrap();
            let wg_hit = cache.get(&wg_key).unwrap().expect("expected WGSL warm hit");
            assert_eq!(wg_hit, wg_art);
        }
    }

    // Also test real graphics vertex/fragment shaders.
    for mf in g_archive.functions.iter().take(4) {
        let mut opts = CompileOptions::default();
        opts.apply_spirv_target_caps(&vk_caps);
        if let Ok(out) = air2_naga::compile_metallib_shader_to_spirv(
            &graphics_bytes,
            mf.name,
            None,
            &opts,
        ) {
            let key = CacheKeyInput {
                input_digest: g_digest,
                input_format: INPUT_METALLIB,
                entry_point: mf.name,
                target_backend: TARGET_SPIRV,
                target_caps: &vk_caps,
                compiler_version: &ver,
                options: CompileCacheOptions::default(),
            }
            .compute_key();
            let art = CachedArtifact {
                target_format: TARGET_SPIRV,
                binding_mask: out.binding_mask(),
                readonly_mask: out.readonly_mask(),
                workgroup_size: out.workgroup_size,
                entry_point: out.entry_point.clone(),
                bytecode: out.to_bytes(),
                graphics_info: Some(CachedGraphicsInfo {
                    fn_type: out.graphics.stage.to_fn_type(),
                    bind_group: out.graphics.bind_group,
                    texture_mask: out.graphics.texture_mask(),
                    sampler_mask: out.graphics.sampler_mask(),
                    vertex_input_mask: out.graphics.vertex_input_mask(),
                    color_output_mask: out.graphics.color_output_mask(),
                    varying_count: out.graphics.varyings.len() as u32,
                    writes_depth: out.graphics.writes_depth,
                    early_fragment_tests: out.graphics.early_fragment_tests,
                    writes_stencil: out.graphics.writes_stencil,
                    uses_layer: out.graphics.uses_layer,
                    immediate_slot: out.immediate_buffer.map_or(0, |b| b.slot),
                    immediate_size: out.immediate_buffer.map_or(0, |b| b.size_bytes),
                    accel_struct_mask: out.graphics.accel_struct_mask(),
                    color_input_mask: out.graphics.color_input_mask(),
                    num_tg_slots: out.tg_slots.len() as u32,
                    tg_slot_mask: out
                        .tg_slots
                        .iter()
                        .fold(0u32, |m, s| m | (1u32 << s.slot)),
                    push_ssbo_mask: 0,
                    shader_flags: 0,
                }),
                tg_slots: out
                    .tg_slots
                    .iter()
                    .map(|s| CachedTgSlot {
                        slot: s.slot,
                        elem_size: s.elem_size,
                        elem_align: s.elem_align,
                        alloc_bytes: s.alloc_bytes,
                        atomic: s.atomic,
                    })
                    .collect(),
            };
            cache.put(&key, &art).unwrap();
            let hit = cache.get(&key).unwrap().expect("expected graphics warm hit");
            assert_eq!(hit, art);
            compiled_count += 1;
        }
    }

    assert!(compiled_count >= 6, "expected at least 6 real shaders compiled & cached");
    assert!(!cold_us.is_empty() && !warm_us.is_empty());
}

#[test]
fn short_lived_handles_enforce_shared_budget_and_preserve_larger_entries() {
    let tmp = TempDirGuard::new("short-lived");
    let cache_dir = tmp.path().join("shared");

    // Simulate short-lived CLI processes opening fresh handles and writing one entry each
    // into a 10 KiB shared budget. Each entry is ~2.2 KiB.
    for seed in 0..8u32 {
        let mut cfg = CacheConfig::read_write(&cache_dir);
        cfg.max_bytes = 10 * 1024;
        let cache = DiskCache::open(cfg).unwrap();
        let k = key_for_seed(500 + seed);
        let a = make_spirv_artifact(500 + seed, 500);
        assert_eq!(cache.put(&k, &a).unwrap(), PutOutcome::Stored);
        thread::sleep(Duration::from_millis(5));
    }
    let disk_bytes = total_a2c_bytes(&cache_dir);
    assert!(
        disk_bytes <= 10 * 1024,
        "short-lived handles exceeded 10 KiB shared budget: {disk_bytes} bytes"
    );

    // Local max_entry_bytes policy miss must NOT unlink another handle's valid larger entry!
    let large_dir = tmp.path().join("large-policy");
    let wide = DiskCache::open(CacheConfig::read_write(&large_dir)).unwrap();
    let k_big = key_for_seed(600);
    let a_big = make_spirv_artifact(600, 2000); // ~8.2 KiB
    assert_eq!(wide.put(&k_big, &a_big).unwrap(), PutOutcome::Stored);

    let mut narrow_cfg = CacheConfig::read_write(&large_dir);
    narrow_cfg.max_entry_bytes = 4096;
    let narrow = DiskCache::open(narrow_cfg).unwrap();
    assert_eq!(narrow.get(&k_big).unwrap(), None);
    assert_eq!(narrow.stats().corruptions, 0);
    assert_eq!(narrow.stats().misses, 1);

    // Entry must still be intact and readable by the wide handle.
    assert_eq!(wide.get(&k_big).unwrap(), Some(a_big));
}

#[test]
fn read_only_handle_observes_epoch_created_later_and_purge_preserves_active_tmp() {
    let tmp = TempDirGuard::new("ro-lazy-epoch");
    let cache_dir = tmp.path().join("lazy");
    fs::create_dir(&cache_dir).unwrap();

    // Open ReadOnly handle BEFORE v<schema>/ exists.
    let ro = DiskCache::open(CacheConfig::read_only(&cache_dir)).unwrap();
    let k = key_for_seed(700);
    let a = make_spirv_artifact(700, 64);
    assert_eq!(ro.get(&k).unwrap(), None);

    // Now a ReadWrite producer initializes the epoch dir and stores an entry.
    let rw = DiskCache::open(CacheConfig::read_write(&cache_dir)).unwrap();
    assert_eq!(rw.put(&k, &a).unwrap(), PutOutcome::Stored);

    // Existing ReadOnly handle lazily discovers the epoch dir and gets a hit!
    assert_eq!(ro.get(&k).unwrap(), Some(a));

    // Place an active in-flight .tmp file (fresh mtime) and an unrelated file inside shard dir.
    let shard_dir = entry_path(&cache_dir, &k).parent().unwrap().to_path_buf();
    let active_tmp = shard_dir.join(".tmp.0123456789abcdef.99999.1.0");
    let unrelated = shard_dir.join("notes.txt");
    fs::write(&active_tmp, b"in-flight").unwrap();
    fs::write(&unrelated, b"keep").unwrap();

    let removed = rw.purge().unwrap();
    assert_eq!(removed, 1);
    assert!(!entry_path(&cache_dir, &k).exists());
    assert!(active_tmp.exists(), "purge must preserve active in-flight temp files");
    assert!(unrelated.exists(), "purge must preserve unrelated files");
}
