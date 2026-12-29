# Standalone MIT C AIRN v1 Decoder and Mesa 25.0 / 26.2 Hook

This directory provides a standalone, MIT-licensed C11 decoder for the versioned
`AIRN` v1 binary shader representation emitted by `air2-nir` (`AIR2_TARGET_AIRN`),
together with Mesa 25.0 and Mesa 26.2 integration support.

## Files

- `airn_format.h` (`MIT`): Wire format structs, opcode tables, Root Block ABI
  constants, and hard allocation caps matching `crates/air2-nir/src/format.rs`.
- `airn_nir_emit.h` (`MIT`): Complete Mesa `nir_builder` lowering helpers
  included by `airn_to_nir.c` when `AIRN_MESA_BUILD` is defined, with
  compile-time ABI guards supporting both Mesa 25.0 (`!AIRN_MESA_26_SPEC`) and
  Mesa 26.2 (`-DAIRN_MESA_26_SPEC=1`).
- `airn_to_nir.c` (`MIT`): Strict bounds-checked `AIRN` v1 binary parser and
  `nir_builder` translator. Builds either inside Mesa (`-DAIRN_MESA_BUILD=1`)
  or standalone against the built-in mock NIR shim for ASan+UBSan testing.
- `mesa-airn-hook.patch`: Minimal 3-file patch targeting upstream Mesa 26.2.x
  (`src/compiler/spirv/meson.build`, `src/compiler/spirv/spirv_to_nir.c`,
  `src/vulkan/util/vk_physical_device_properties_gen.py`) that compiles AIRN
  with `-DAIRN_MESA_BUILD=1 -DAIRN_USE_MESA_SHADER_STAGE=1 -DAIRN_MESA_26_SPEC=1`,
  intercepts `AIRN_MAGIC` at the entry of `spirv_to_nir()` (covering RADV, ANV,
  NVK, Turnip, PanVK, V3DV, and Lavapipe), and appends `airn/1` to `driverInfo`
  in `vk_common_GetPhysicalDeviceProperties2()`.
- `airn_to_nir_test.c`, `airn_mesa_build_test.c`, `test_mesa_nir_stub.h`:
  Host ASan+UBSan verification suites validating real Apple Metal kernels,
  600 mutated/truncated inputs, `u32` overflow caps, and both Mesa 25.0 and
  Mesa 26.2 NIR ABI builds.

## Host Verification (ASan + UBSan)

```sh
make airn-c-test
```

## Building Inside Upstream Mesa 25.0.x or 26.2.x

1. Copy `airn_format.h`, `airn_nir_emit.h`, and `airn_to_nir.c` into
   `<mesa>/src/compiler/spirv/`.
2. For Mesa 26.2.x, apply the hook patch directly:
   ```sh
   git -C <mesa> apply /path/to/air2/mesa/mesa-airn-hook.patch
   ```
   For Mesa 25.0.x, wire `airn_to_nir()` into `spirv_to_nir()` passing
   `(words, word_count, spec, num_spec, stage, entry_point_name, options, nir_options)`
   and compile with `-DAIRN_MESA_BUILD=1` (adding `-DAIRN_USE_MESA_SHADER_STAGE=1`
   on Mesa 25.3+ where `gl_shader_stage` was renamed to `mesa_shader_stage`, and
   omitting `-DAIRN_MESA_26_SPEC=1` to use Mesa 25 `nir_build_{load,store}_global`,
   `nir_ffma`, and the flat `nir_spirv_specialization` array ABI).
3. Build Mesa normally with Meson/Ninja (`-Dvulkan-drivers=amd,freedreno,panfrost,...`).
   In Mesa debug builds (`-Db_ndebug=false`) on drivers that go through
   `src/vulkan/runtime/vk_nir.c`, also allow `AIRN_MAGIC` alongside
   `SPIR_V_MAGIC_NUMBER` in `vk_spirv_version()` / `vk_spirv_to_nir()` debug
   assertions.
