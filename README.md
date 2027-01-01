# air2

AIR to anything. `air2` is an Apache-2.0 hub-and-spoke compiler and container library for Apple Metal AIR (`.metallib`) and `MTLBinaryArchive` graphics and compute shaders.

- Project site: <https://air2.kido.sh/>
- Interactive WebGPU playground (runs in the browser): <https://air2.kido.sh/playground/>

## Pipeline

```text
MTLBinaryArchive ---- native binary extraction (G13..G18) ----> Apple GPU machine code
                          | arch mismatch: fall back to AIR compilation
                          v
.metallib / AIR bitcode -> air2-core (AIR IR) -> air2-lower (canonical LIR) -> air2-spirv   spirv-bda
                                |                                          -> air2-nir     airn (AIRN v1 -> Mesa NIR)
                                +-> air2-naga  wgsl (and naga SPIR-V for spirv)
                                +-> air2-llvm  spirv (optional, LLVM 18..23)
```

| CLI target | C target | Backend | Output |
| --- | --- | --- | --- |
| `spirv` | `AIR2_TARGET_SPIRV` | `air2-llvm` for compute when built with `llvm`; `air2-naga` for vertex/fragment, textures/samplers, ray queries, function constants, and builds without `llvm` | Vulkan 1.3 SPIR-V (1.6 from LLVM, 1.5 from naga) |
| `spirv-bda` | `AIR2_TARGET_SPIRV_BDA` | `air2-spirv`, no LLVM | Vulkan 1.3 `PhysicalStorageBuffer64` SPIR-V 1.5 |
| `wgsl` | `AIR2_TARGET_WGSL` | `air2-naga`, no LLVM | Validated WebGPU WGSL |
| `airn` | `AIR2_TARGET_AIRN` | `air2-nir`, no LLVM | AIRN v1 binary, decoded into NIR by `mesa/airn_to_nir.c` |

## Workspace Crates

| Crate | Builds for | Description |
| --- | --- | --- |
| `air2-core` | native, `wasm32-unknown-unknown` | Zero-dependency `.metallib` (MTLB and Mach-O FAT) parser, LLVM bitstream and AIR bitcode decoder, typed IR, CFG structurizer, `MTLBinaryArchive` Mach-O 64 extractor, target capability profiles, GPU driver quirks, `Frontend` / `Backend` traits |
| `air2-cache` | native | Content-addressed persistent compilation cache for Apple AIR shaders and reflection metadata |
| `air2-lower` | native, `wasm32-unknown-unknown` | Backend-agnostic Apple AIR lowering analysis and canonical LIR |
| `air2-spirv` | native, `wasm32-unknown-unknown` | Direct Vulkan 1.3 `PhysicalStorageBuffer64` SPIR-V emitter consuming canonical LIR |
| `air2-nir` | native, `wasm32-unknown-unknown` | Versioned binary AIRN encoder and strict verifier consuming canonical LIR |
| `air2-naga` | native, `wasm32-unknown-unknown` | Apple AIR to Naga IR and WebGPU WGSL backend built on upstream [gfx-rs/wgpu](https://github.com/gfx-rs/wgpu) `naga` 31; feature `spv` enables naga SPIR-V output |
| `air2-llvm` | native (macOS, Linux) | Native C++ LLVM-backed Apple AIR to Vulkan 1.3 SPIR-V compiler backend |
| `air2-capi` | native (`libair2.a`, `.so`, `.dylib`) | Stable versioned C99 ABI library (`libair2`); feature `llvm` (default) pulls in `air2-llvm` |
| `air2-cli` | native (`air2` binary) | Command-line compiler, inspector, archive extractor, and benchmark tool for Apple AIR |

## Capabilities

- **Compute and graphics**: compute kernels plus vertex and fragment shaders, with reflection for buffers, textures, samplers, vertex inputs, varyings, color outputs, and dynamic `[[threadgroup(N)]]` slots.
- **Push-SSBO and buffer device address**: `spirv-bda` addresses buffers through a read-only Root Block over `PhysicalStorageBuffer64`. Provably single-root, non-escaping buffers are promoted to Set 0 push-descriptor SSBOs when `VK_EXT_robustness2` `robustBufferAccess2` is available (`air2-lower/src/push_ssbo.rs`, `air2-spirv/src/push_ssbo.rs`).
- **GPU driver quirk profiles**: `crates/air2-core/src/quirks.rs` holds a data-driven table keyed by vendor, driver ID, device, and version range (RADV, ANV, NVIDIA and NVK, Mali and PanVK, Turnip, V3D, Honeykrisp, Dawn, WebKit). Exposed as `air2_resolve_gpu_quirks` and `air2_caps_apply_gpu_quirks`.
- **Configurable `LocalSizeId` SpecIds**: `TargetCaps::local_size_spec_id_base` defaults to `65536` (IDs `65536..65538`, outside the Metal function constant range `0..65535`); the `hikari-g18` profile uses `1000`. Collisions with bound function constants are rejected.
- **Cooperative matrix**: with `has_coop_matrix_fp16_8x8` / `has_coop_matrix_fp32_8x8` set, `air.simdgroup_matrix_8x8_*` operations lower to `SPV_KHR_cooperative_matrix` 8x8 MMA. Without those capabilities, lowering falls back to subgroup shuffle and register MMA.
- **Persistent shader disk cache** (`air2-cache`): SHA-256 keys over AIR bytes, entry point, target, caps, compiler version, and options. Modes `off` (zero filesystem I/O), `ro`, and `rw`; atomic publication, envelope verification with bypass on corruption, and bounded LRU eviction.
- **Native binary extraction**: `air2_core::extract_native_binary` / `air2_archive_extract_native` read Mach-O 64 `__TEXT,__text` slices from `MTLBinaryArchive` with bounds checks, a 16 MiB cap, `G13`..`G18` filtering, and G18 `0x40`-byte preamble stripping. An architecture mismatch returns `AIR2_ERR_ARCH_MISMATCH` so callers fall back to AIR compilation.
- **Stable C99 ABI**: `include/air2.h` (`AIR2_ABI_VERSION 1`) with versioned structs, no panics across FFI, explicit free functions, and `air2.pc.in` for pkg-config.
- **Pluggable frontends and backends**: implement `Frontend` / `Backend` in Rust or register an `air2_frontend_t` with `air2_context_register_frontend` in C. Input and target IDs from `0x10000` are reserved for custom formats. A built-in MSL source frontend (`AIR2_INPUT_MSL_SOURCE`) emits GLSL 450 and SPIR-V via `glslangValidator`.

## Building

### Prerequisites

- Rust 1.87 or newer (minimum for `naga` / `wgpu` 31); `rustup target add wasm32-unknown-unknown` for browser builds.
- For `air2-llvm` (default in `air2-capi` and `air2-cli`): LLVM 18 through 23. `llvm-config` is found via `AIR2_LLVM_CONFIG`, `LLVM_CONFIG`, Homebrew (`/opt/homebrew/opt/llvm`, `/usr/local/opt/llvm`), or `llvm-config-NN` on `PATH`. Khronos SPIR-V headers are vendored in `crates/air2-llvm/cpp/include`.
- Optional: `spirv-val` on `PATH` (tests validate SPIR-V when present), a Vulkan or Metal adapter for WebGPU execution tests, and `glslangValidator` (or `AIR2_GLSLANG_PATH`) for MSL to SPIR-V.

### Cargo

```sh
cargo build --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Fail instead of skipping when no WebGPU adapter is available
AIR2_REQUIRE_WEBGPU=1 cargo test --workspace

# CLI without LLVM
cargo build -p air2-cli --no-default-features

# Browser crates (no LLVM, no C/C++)
cargo check -p air2-core -p air2-lower -p air2-spirv -p air2-nir -p air2-naga --target wasm32-unknown-unknown
```

### Make

Cargo is the build source of truth; the `Makefile` wraps it:

```sh
make build | release | test | clippy | wasm-check
make capi-test                 # tests/capi_test.c against libair2.a
make airn-c-test               # AIRN -> NIR decoder under ASan/UBSan (see mesa/README.md)
make install PREFIX=/usr/local # libair2.a, libair2.{so,dylib}, air2.h, air2.pc, air2
```

## CLI

```sh
K=crates/air2-naga/tests/fixtures/real_apple_kernels.metallib
G=crates/air2-naga/tests/fixtures/real_graphics_shaders.metallib

air2 inspect $K
air2 compile $K --kernel matmul_tiled --target spirv -o matmul.spv
air2 compile $K --kernel matmul_tiled --target spirv --profile hikari-g18 --coop-matrix-fp16 -o matmul_g18.spv
air2 compile $K --kernel vec_add --target spirv-bda -o vec_add.spv
air2 compile $K --kernel vec_add --target airn -o vec_add.airn
air2 compile $K --kernel saxpy_fc --target wgsl --fc 0=true --fc 1=3.25 -o saxpy.wgsl
air2 compile $G --function cube_vertex --target wgsl -o cube.wgsl
air2 compile $G --function textured_quad_fragment --target spirv -o quad.spv
air2 compile $K --kernel vec_add --target spirv --air-cache=rw --air-cache-dir ./air-cache -o vec_add.spv
air2 subset $K --kernel vec_add --match 'saxpy*' -o subset.metallib
air2 extract-archive shaders.binarchive --arch g18 -o shader.bin
air2 bench $K --iterations 50 --target all
```

Profiles: `vulkan`, `hikari-g18`, `mali`, `v3d`, `webgpu`. The cache also reads `KIDO_AIR_CACHE` (`off|ro|rw`) and `KIDO_AIR_CACHE_DIR`; with a directory and no mode, it defaults to `rw`. Run `air2` without arguments for the full option list.

## C and CMake Integration

```c
#include "air2.h"

air2_target_caps_t caps;
air2_caps_init_preset(&caps, AIR2_PROFILE_VULKAN_GENERIC);

air2_compile_result_t res;
char err[256];
if (air2_compile_metallib_spirv(mlib, mlib_len, "vec_add", &caps, &res, err, sizeof(err)) == AIR2_OK) {
  /* res.data / res.data_len hold SPIR-V words */
  air2_result_free(&res);
}
```

pkg-config after `make install`:

```sh
cc app.c $(pkg-config --cflags --libs --static air2)
```

CMake builds `libair2` through Cargo and exports the imported target `air2::air2` (static by default, `-DAIR2_BUILD_SHARED=ON` for the shared library):

```sh
cmake -S . -B build -DAIR2_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

```cmake
add_subdirectory(air2)
target_link_libraries(app PRIVATE air2::air2)
```

## Mesa

`mesa/` contains an MIT-licensed C11 AIRN v1 decoder (`airn_to_nir.c`) and `mesa-airn-hook.patch` for Mesa 25.0 and 26.2. See [`mesa/README.md`](mesa/README.md).

## License

Apache License, Version 2.0 ([LICENSE](LICENSE)). Files under `mesa/` are MIT-licensed. Vendored Khronos SPIR-V headers under `crates/air2-llvm/cpp/include/spirv/unified1/` are MIT-licensed.
