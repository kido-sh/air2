// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn air2_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_air2"))
}

fn real_metallib_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../air2-naga/tests/fixtures/real_apple_kernels.metallib")
}

#[test]
fn cli_inspect_compile_and_bench_work_end_to_end() {
    let mlib = real_metallib_path();

    // 1. inspect
    let inspect = Command::new(air2_bin())
        .arg("inspect")
        .arg(&mlib)
        .output()
        .expect("run air2 inspect");
    assert!(
        inspect.status.success(),
        "inspect failed: {}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    let stdout = String::from_utf8_lossy(&inspect.stdout);
    assert!(stdout.contains("vec_add"));
    assert!(stdout.contains("matmul_tiled"));
    assert!(stdout.contains("total=6 compute=6"));

    // 2. compile to SPIR-V with hikari-g18 profile
    let tmp_spv = std::env::temp_dir().join(format!("air2_cli_test_{}.spv", std::process::id()));
    let comp_spv = Command::new(air2_bin())
        .args(["compile"])
        .arg(&mlib)
        .args(["--kernel", "vec_add", "--target", "spirv", "--profile", "hikari-g18", "-o"])
        .arg(&tmp_spv)
        .output()
        .expect("run air2 compile spirv");
    assert!(
        comp_spv.status.success(),
        "compile spirv failed: {}",
        String::from_utf8_lossy(&comp_spv.stderr)
    );
    let spv_bytes = fs::read(&tmp_spv).expect("read emitted spv");
    assert!(spv_bytes.len() >= 20 && spv_bytes.len().is_multiple_of(4));
    assert_eq!(u32::from_le_bytes(spv_bytes[0..4].try_into().unwrap()), 0x0723_0203);
    let _ = fs::remove_file(&tmp_spv);

    // 3. compile to WGSL
    let tmp_wgsl = std::env::temp_dir().join(format!("air2_cli_test_{}.wgsl", std::process::id()));
    let comp_wgsl = Command::new(air2_bin())
        .args(["compile"])
        .arg(&mlib)
        .args(["--kernel", "vec_add", "--target", "wgsl", "--workgroup", "64,1,1", "-o"])
        .arg(&tmp_wgsl)
        .output()
        .expect("run air2 compile wgsl");
    assert!(
        comp_wgsl.status.success(),
        "compile wgsl failed: {}",
        String::from_utf8_lossy(&comp_wgsl.stderr)
    );
    let wgsl_text = fs::read_to_string(&tmp_wgsl).expect("read emitted wgsl");
    assert!(wgsl_text.contains("@compute"));
    assert!(wgsl_text.contains("fn vec_add"));
    let _ = fs::remove_file(&tmp_wgsl);

    // 4. bench
    let bench = Command::new(air2_bin())
        .arg("bench")
        .arg(&mlib)
        .args(["--iterations", "2", "--target", "all"])
        .output()
        .expect("run air2 bench");
    assert!(
        bench.status.success(),
        "bench failed: {}",
        String::from_utf8_lossy(&bench.stderr)
    );
    let bench_out = String::from_utf8_lossy(&bench.stdout);
    assert!(bench_out.contains("[parse]"));
    assert!(bench_out.contains("[wgsl]"));
    assert!(bench_out.contains("[spirv]"));

    // 5. compile with --fc and --wgsl-matrix-tier
    let tmp_fc = std::env::temp_dir().join(format!("air2_cli_fc_{}.wgsl", std::process::id()));
    let comp_fc = Command::new(air2_bin())
        .args(["compile"])
        .arg(&mlib)
        .args([
            "--kernel",
            "saxpy_fc",
            "--target",
            "wgsl",
            "--wgsl-matrix-tier",
            "baseline",
            "--fc",
            "0=true",
            "--fc",
            "1=3.25",
            "-o",
        ])
        .arg(&tmp_fc)
        .output()
        .expect("run air2 compile --fc");
    assert!(
        comp_fc.status.success(),
        "compile --fc failed: {}",
        String::from_utf8_lossy(&comp_fc.stderr)
    );
    let fc_wgsl = fs::read_to_string(&tmp_fc).expect("read fc wgsl");
    assert!(fc_wgsl.contains("fn saxpy_fc"));
    assert!(!fc_wgsl.contains("enable subgroups"));
    let _ = fs::remove_file(&tmp_fc);

    // 6. subset extraction + inspect + compile round-trip
    let tmp_sub =
        std::env::temp_dir().join(format!("air2_cli_subset_{}.metallib", std::process::id()));
    let sub = Command::new(air2_bin())
        .args(["subset"])
        .arg(&mlib)
        .args(["--kernel", "vec_add", "--match", "saxpy*", "-o"])
        .arg(&tmp_sub)
        .output()
        .expect("run air2 subset");
    assert!(
        sub.status.success(),
        "subset failed: {}",
        String::from_utf8_lossy(&sub.stderr)
    );
    let sub_inspect = Command::new(air2_bin())
        .args(["inspect"])
        .arg(&tmp_sub)
        .output()
        .expect("inspect subset");
    assert!(sub_inspect.status.success());
    let sub_out = String::from_utf8_lossy(&sub_inspect.stdout);
    assert!(sub_out.contains("vec_add"));
    assert!(sub_out.contains("saxpy_fc"));
    assert!(sub_out.contains("total=2 compute=2"));
    let _ = fs::remove_file(&tmp_sub);
}

#[test]
fn cli_inspect_and_compile_graphics_shaders_wgsl_and_spirv() {
    let mlib = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../air2-naga/tests/fixtures/real_graphics_shaders.metallib");

    // 1. inspect reports vertex, fragment, and compute shaders.
    let inspect = Command::new(air2_bin())
        .args(["inspect"])
        .arg(&mlib)
        .output()
        .expect("run air2 inspect on graphics metallib");
    assert!(
        inspect.status.success(),
        "inspect failed: {}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    let stdout = String::from_utf8_lossy(&inspect.stdout);
    assert!(stdout.contains("total=6 compute=1 vertex=2 fragment=3"), "{stdout}");
    assert!(stdout.contains("cube_vertex"));
    assert!(stdout.contains("textured_quad_fragment"));
    assert!(stdout.contains("mrt_fragment"));

    // 2. compile vertex shader to WGSL using --function alias.
    let tmp_vs_wgsl = std::env::temp_dir().join(format!("air2_cli_vs_{}.wgsl", std::process::id()));
    let comp_vs = Command::new(air2_bin())
        .args(["compile"])
        .arg(&mlib)
        .args(["--function", "cube_vertex", "--target", "wgsl", "-o"])
        .arg(&tmp_vs_wgsl)
        .output()
        .expect("run air2 compile vertex wgsl");
    assert!(
        comp_vs.status.success(),
        "compile vertex wgsl failed: {}",
        String::from_utf8_lossy(&comp_vs.stderr)
    );
    let vs_wgsl = fs::read_to_string(&tmp_vs_wgsl).expect("read vs wgsl");
    assert!(vs_wgsl.contains("@vertex"));
    assert!(vs_wgsl.contains("fn cube_vertex"));
    let _ = fs::remove_file(&tmp_vs_wgsl);

    // 3. compile textured fragment shader to SPIR-V (auto-routed to air2-naga).
    let tmp_fs_spv = std::env::temp_dir().join(format!("air2_cli_fs_{}.spv", std::process::id()));
    let comp_fs = Command::new(air2_bin())
        .args(["compile"])
        .arg(&mlib)
        .args(["--function", "textured_quad_fragment", "--target", "spirv", "-o"])
        .arg(&tmp_fs_spv)
        .output()
        .expect("run air2 compile fragment spirv");
    assert!(
        comp_fs.status.success(),
        "compile fragment spirv failed: {}",
        String::from_utf8_lossy(&comp_fs.stderr)
    );
    let spv_bytes = fs::read(&tmp_fs_spv).expect("read emitted fragment spv");
    assert!(spv_bytes.len() >= 20 && spv_bytes.len().is_multiple_of(4));
    assert_eq!(
        u32::from_le_bytes(spv_bytes[0..4].try_into().unwrap()),
        0x0723_0203
    );
    let _ = fs::remove_file(&tmp_fs_spv);
}
