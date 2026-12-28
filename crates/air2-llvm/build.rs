// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_llvm_config() -> PathBuf {
    for var in ["AIR2_LLVM_CONFIG", "LLVM_CONFIG"] {
        if let Ok(val) = env::var(var) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if p.is_file() || Command::new(&p).arg("--version").output().is_ok() {
                    return p;
                }
            }
        }
    }

    let standard_paths = [
        "/opt/homebrew/opt/llvm/bin/llvm-config",
        "/usr/local/opt/llvm/bin/llvm-config",
    ];
    for path in standard_paths {
        let p = Path::new(path);
        if p.is_file() {
            return p.to_path_buf();
        }
    }

    let candidates = [
        "llvm-config-23",
        "llvm-config-22",
        "llvm-config-21",
        "llvm-config-20",
        "llvm-config-19",
        "llvm-config-18",
        "llvm-config",
    ];
    for cand in candidates {
        if Command::new(cand).arg("--version").output().is_ok() {
            return PathBuf::from(cand);
        }
    }

    panic!(
        "air2-llvm: could not find llvm-config (checked AIR2_LLVM_CONFIG, LLVM_CONFIG, Homebrew, and PATH)"
    );
}

fn run_llvm_config(llvm_config: &Path, args: &[&str]) -> String {
    let out = Command::new(llvm_config)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", llvm_config.display()));
    assert!(
        out.status.success(),
        "{} {:?} failed: {}",
        llvm_config.display(),
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .expect("non-UTF8 output from llvm-config")
        .trim()
        .to_string()
}

fn main() {
    println!("cargo:rerun-if-env-changed=AIR2_LLVM_CONFIG");
    println!("cargo:rerun-if-env-changed=LLVM_CONFIG");
    println!("cargo:rerun-if-env-changed=AIR2_SPIRV_INCDIR");
    println!("cargo:rerun-if-changed=cpp/air2spv.h");
    println!("cargo:rerun-if-changed=cpp/air2spv_internal.h");
    println!("cargo:rerun-if-changed=cpp/air2spv_core.cpp");
    println!("cargo:rerun-if-changed=cpp/air2spv_setup.cpp");
    println!("cargo:rerun-if-changed=cpp/air2spv_memory.cpp");
    println!("cargo:rerun-if-changed=cpp/air2spv_matrix.cpp");
    println!("cargo:rerun-if-changed=cpp/air2spv_intrinsics.cpp");
    println!("cargo:rerun-if-changed=cpp/air2spv_lower.cpp");
    println!("cargo:rerun-if-changed=cpp/metallib.cpp");
    println!("cargo:rerun-if-changed=cpp/metallib.h");
    println!("cargo:rerun-if-changed=../../include/air2.h");
    println!("cargo:rerun-if-changed=cpp/include/spirv/unified1/spirv.hpp");
    println!("cargo:rerun-if-changed=cpp/include/spirv/unified1/GLSL.std.450.h");

    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if target_arch == "wasm32" {
        panic!("air2-llvm is a native LLVM C++ backend and cannot target wasm32; use air2-core + air2-naga for wasm32");
    }

    let llvm_config = find_llvm_config();
    let cxxflags = run_llvm_config(&llvm_config, &["--cxxflags"]);
    let libdir = run_llvm_config(&llvm_config, &["--libdir"]);
    let shared_mode = run_llvm_config(&llvm_config, &["--shared-mode"]);

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .file("cpp/metallib.cpp")
        .file("cpp/air2spv_core.cpp")
        .file("cpp/air2spv_setup.cpp")
        .file("cpp/air2spv_memory.cpp")
        .file("cpp/air2spv_matrix.cpp")
        .file("cpp/air2spv_intrinsics.cpp")
        .file("cpp/air2spv_lower.cpp")
        .include("cpp")
        .include("../../include");

    if let Ok(custom_spv) = env::var("AIR2_SPIRV_INCDIR") {
        let trimmed = custom_spv.trim();
        if !trimmed.is_empty() {
            build.include(trimmed);
        }
    }
    build.include("cpp/include");

    build
        .flag_if_supported("-std=c++17")
        .flag_if_supported("-fno-exceptions")
        .flag_if_supported("-fvisibility=hidden")
        .flag_if_supported("-Wall")
        .flag_if_supported("-Wextra")
        .flag_if_supported("-Wno-unused-parameter")
        .flag_if_supported("-Wno-deprecated-declarations");

    for token in cxxflags.split_whitespace() {
        if let Some(inc) = token.strip_prefix("-I") {
            if !inc.is_empty() {
                build.include(inc);
            }
        } else if let Some(def) = token.strip_prefix("-D") {
            if let Some((k, v)) = def.split_once('=') {
                build.define(k, v);
            } else if !def.is_empty() {
                build.define(def, None);
            }
        } else if token.starts_with("-isystem") || token == "-stdlib=libc++" {
            build.flag(token);
        }
    }

    build.compile("air2_llvm_backend");

    println!("cargo:rustc-link-search=native={libdir}");

    let components = [
        "core",
        "bitreader",
        "scalaropts",
        "transformutils",
        "analysis",
        "passes",
        "support",
    ];

    if shared_mode == "shared" {
        let mut args = vec!["--link-shared", "--libs"];
        args.extend_from_slice(&components);
        let libs = run_llvm_config(&llvm_config, &args);
        for token in libs.split_whitespace() {
            if let Some(lib) = token.strip_prefix("-l") {
                println!("cargo:rustc-link-lib=dylib={lib}");
            }
        }
    } else {
        let mut args = vec!["--link-static", "--libs"];
        args.extend_from_slice(&components);
        let libs = run_llvm_config(&llvm_config, &args);
        for token in libs.split_whitespace() {
            if let Some(lib) = token.strip_prefix("-l") {
                println!("cargo:rustc-link-lib=static={lib}");
            }
        }
        let syslibs = run_llvm_config(&llvm_config, &["--link-static", "--system-libs"]);
        for token in syslibs.split_whitespace() {
            if let Some(lib) = token.strip_prefix("-l") {
                println!("cargo:rustc-link-lib={lib}");
            }
        }
    }
}
