// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Emits a deterministic build-time codegen fingerprint (`AIR2_BUILD_FINGERPRINT`)
//! hashed over the compiler crate sources so cache keys automatically invalidate
//! whenever IR lowering or backend codegen changes.

use std::fs;
use std::path::{Path, PathBuf};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect_files(&p, out);
        } else if p.is_file() {
            let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
            if matches!(ext, "rs" | "cpp" | "cc" | "c" | "h" | "toml") {
                out.push(p);
            }
        }
    }
}

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let crates_dir = manifest_dir.parent().unwrap_or(&manifest_dir);
    let root_dir = crates_dir.parent().unwrap_or(crates_dir);

    let watched_dirs = [
        crates_dir.join("air2-core/src"),
        crates_dir.join("air2-lower/src"),
        crates_dir.join("air2-naga/src"),
        crates_dir.join("air2-nir/src"),
        crates_dir.join("air2-spirv/src"),
        crates_dir.join("air2-llvm/src"),
        crates_dir.join("air2-llvm/cpp"),
        crates_dir.join("air2-capi/src"),
    ];
    let watched_files = [
        root_dir.join("Cargo.toml"),
        root_dir.join("include/air2.h"),
        crates_dir.join("air2-naga/Cargo.toml"),
        crates_dir.join("air2-llvm/Cargo.toml"),
    ];

    let mut files = Vec::new();
    for d in &watched_dirs {
        println!("cargo:rerun-if-changed={}", d.display());
        collect_files(d, &mut files);
    }
    for f in &watched_files {
        if f.is_file() {
            println!("cargo:rerun-if-changed={}", f.display());
            files.push(f.clone());
        }
    }
    files.sort();
    files.dedup();

    let mut h1 = FNV_OFFSET;
    let mut h2 = FNV_OFFSET ^ 0x9e37_79b9_7f4a_7c15;
    for path in &files {
        println!("cargo:rerun-if-changed={}", path.display());
        let rel = path.strip_prefix(root_dir).unwrap_or(path);
        let rel_str = rel.to_string_lossy();
        h1 = fnv_update(h1, rel_str.as_bytes());
        h1 = fnv_update(h1, &[0]);
        h2 = fnv_update(h2, rel_str.as_bytes());
        if let Ok(bytes) = fs::read(path) {
            h1 = fnv_update(h1, &(bytes.len() as u64).to_le_bytes());
            h1 = fnv_update(h1, &bytes);
            h2 = fnv_update(h2, &bytes);
            h2 = fnv_update(h2, &(bytes.len() as u64).to_be_bytes());
        }
    }

    println!("cargo:rustc-env=AIR2_BUILD_FINGERPRINT={h1:016x}{h2:016x}");
}
