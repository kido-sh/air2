# air2

Standalone Apache-2.0 compiler and container library for Apple Metal AIR (`.metallib`) and `MTLBinaryArchive` compute shaders.

`air2` provides a unified shader compilation stack targeting Vulkan 1.3 SPIR-V 1.6, Apple Silicon direct-Metal SPIR-V backends, and WebGPU WGSL, while keeping its core parser and WebGPU backend 100% pure Rust for `wasm32-unknown-unknown` browser execution.

## Architecture

`air2` is organized as a single Cargo workspace structured as a hub-and-spoke compiler around Apple AIR:

| Crate | Target Support | Purpose |
| --- | --- | --- |
| `air2-core` | Native + `wasm32-unknown-unknown` | Zero-dependency `.metallib` (MTLB and Mach-O FAT) parser, LLVM bitstream and AIR bitcode decoder, typed IR, CFG structurizer, Tier-0 `MTLBinaryArchive` Mach-O 64 extractor, target capability profiles, and hub-and-spoke `Frontend` / `Backend` traits |
| `air2-naga` | Native + `wasm32-unknown-unknown` | Zero-LLVM Apple AIR to Naga IR and validated WebGPU WGSL backend (`WgslBackend`) |
| `air2-llvm` | Native (macOS / Linux) | Phase 1 LLVM-backed Apple AIR to Vulkan 1.3 / SPIR-V 1.6 compiler (`SpirvBackend`) with configurable `LocalSizeId` SpecId base, BF16 software lowering, zero-Int64 index narrowing, 32-lane subgroup emulation on 16-lane GPUs, and probe-gated `SPV_KHR_cooperative_matrix` 8x8 MMA lowering |
| `air2-capi` | Native (`libair2.a` / `.so` / `.dylib`) | Stable versioned C99 ABI matching [`include/air2.h`](include/air2.h) and `air2.pc.in` |
| `air2-cli` | Native (`air2` binary) | CLI for inspecting `.metallib` archives, compiling to SPIR-V or WGSL, extracting Tier-0 native binaries, and benchmarking throughput |

### Key Capabilities

- **Configurable `LocalSizeId` SpecIds**: `TargetCaps::local_size_spec_id_base` defaults to `65536` (`65536..65538`, outside Metal's `0..65535` function constant range) for generic Vulkan, Mali PanVK, and Broadcom V3D, and sets `1000` (`1000..1002`) for the `HikariG18` profile. Function constant SpecId collisions against `[base, base + 2]` are checked dynamically.
- **Capability-Gated `SPV_KHR_cooperative_matrix`**: When `has_coop_matrix_fp16_8x8` or `has_coop_matrix_fp32_8x8` is enabled after driver probing, compatible `air.simdgroup_matrix_8x8_*` operations (`create`/`fill`, `load`, `multiply`, `multiply_accumulate`, `store`, loop-carried PHIs, and selects) lower to `SPV_KHR_cooperative_matrix` (`OpTypeCooperativeMatrixKHR`, `OpCooperativeMatrixLoadKHR`, `OpCooperativeMatrixMulAddKHR`, `OpCooperativeMatrixStoreKHR`) under `MemoryModelVulkan`. When capability flags are disabled or an access pattern cannot safely map to opaque cooperative matrices, lowering falls back cleanly to bit-exact subgroup/register 8x8 MMA.
- **Tier-0 `MTLBinaryArchive` Native Extraction**: `air2_core::extract_native_binary` and `air2_archive_extract_native` parse Mach-O 64 `LC_SEGMENT_64` `__TEXT,__text` payloads with overflow checks, 16 MiB bounds enforcement, GPU architecture filtering (`G13` through `G18`), and Apple G18 `0x40`-byte NOP preamble stripping. Architecture mismatches return a distinct status so callers fall through to Tier-1 AIR compilation.
- **Reusable `air2_context_t` and Pluggable `air2_frontend_t`**: External frontends (MSL, CUDA PTX, ROCm bitcode, or custom format IDs `>= 0x10000`) register via `Frontend` in Rust or `air2_context_register_frontend` in C, lower into Apple AIR, and compile through any registered backend in one call with guaranteed intermediate buffer cleanup.

## Building

### Prerequisites

- Rust 1.80+ (`wasm32-unknown-unknown` target for browser builds)
- For native SPIR-V compilation (`air2-llvm`): LLVM 18 through 23 (`llvm-config` on `PATH`, Homebrew `/opt/homebrew/opt/llvm/bin/llvm-config`, or `AIR2_LLVM_CONFIG=/path/to/llvm-config`). Khronos unified1 SPIR-V headers are vendored in `crates/air2-llvm/cpp/include`.

### Cargo

```sh
# Build all workspace crates
cargo build --workspace --release

# Run tests and clippy
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Verify pure-Rust browser target (zero LLVM dependency)
cargo check -p air2-core -p air2-naga --target wasm32-unknown-unknown
```

### Makefile and CMake

Cargo is the single build source of truth. Thin `Makefile` and `CMakeLists.txt` wrappers are provided for C/C++ consumers:

```sh
# Build and run the standalone C99 ABI test against libair2.a
make capi-test

# Install libair2.a, libair2.so/.dylib, include/air2.h, air2.pc, and air2 CLI
make install PREFIX=/usr/local

# CMake integration exporting target air2::air2
cmake -S . -B build -DAIR2_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

## CLI Usage

```sh
# Inspect functions inside a .metallib
air2 inspect shaders.metallib

# Compile a kernel to Vulkan 1.3 SPIR-V (generic profile, SpecId 65536..65538)
air2 compile shaders.metallib --kernel matmul_tiled --target spirv --profile vulkan -o matmul.spv

# Compile for Hikari G18 (SpecId 1000..1002) with hardware FP16 cooperative matrix enabled
air2 compile shaders.metallib --kernel gemm_fp16 --target spirv --profile hikari-g18 --coop-matrix-fp16 -o gemm.spv

# Compile to validated WebGPU WGSL
air2 compile shaders.metallib --kernel vec_add --target wgsl --workgroup 64,1,1 -o vec_add.wgsl

# Extract a Tier-0 native binary slice from an MTLBinaryArchive
air2 extract-archive kernel.binarchive --arch g18 -o kernel.bin

# Measure parse, WGSL, and SPIR-V throughput
air2 bench shaders.metallib --iterations 50 --target all
```

## C99 ABI Quick Start

```c
#include "air2.h"

air2_target_caps_t caps;
air2_caps_init_preset(&caps, AIR2_PROFILE_HIKARI_G18);
caps.has_coop_matrix_fp16_8x8 = true; /* enable only when device reports support */

air2_compile_result_t res;
char err[256];
if (air2_compile_metallib_spirv(mlib, mlib_len, "gemm_fp16", &caps, &res, err, sizeof(err)) == AIR2_OK) {
  /* use res.data (res.data_len bytes of SPIR-V) */
  air2_result_free(&res);
}
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Vendored Khronos SPIR-V unified1 enum headers under `crates/air2-llvm/cpp/include/spirv/unified1/` are MIT-licensed.
