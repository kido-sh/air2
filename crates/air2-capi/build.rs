// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

fn main() {
    println!("cargo:rerun-if-changed=c/msl2glsl.c");
    println!("cargo:rerun-if-changed=c/msl2glsl.h");
    println!("cargo:rerun-if-changed=../../include/air2.h");

    let mut build = cc::Build::new();
    build
        .file("c/msl2glsl.c")
        .include("c")
        .include("../../include")
        .flag_if_supported("-std=c11")
        .flag_if_supported("-Wall")
        .flag_if_supported("-Wextra")
        .flag_if_supported("-Werror")
        .flag_if_supported("-Wno-unused-parameter")
        .flag_if_supported("-fvisibility=hidden");

    build.compile("air2_msl2glsl");
}
