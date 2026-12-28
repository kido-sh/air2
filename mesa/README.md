# Standalone MIT C AIRN v1 Decoder and Mesa 25.0 Hook

This directory provides a standalone, MIT-licensed C11 decoder for the versioned
`AIRN` v1 binary shader representation emitted by `air2-nir` (`AIR2_TARGET_AIRN`),
together with a minimal Mesa 25.0 integration patch.

## Files

- `airn_format.h` (`MIT`): Wire format structs, opcode tables, Root Block ABI
  constants, and hard allocation caps matching `crates/air2-nir/src/format.rs`.
- `airn_nir_emit.h` (`MIT`): Complete Mesa `nir_builder` lowering helpers
  included by `airn_to_nir.c` when `AIRN_MESA_BUILD` is defined.
- `airn_to_nir.c` (`MIT`): Strict bounds-checked `AIRN` v1 binary parser and
  `nir_builder` translator. Builds either inside Mesa (`-DAIRN_MESA_BUILD=1`)
  or standalone against the built-in mock NIR shim for ASan+UBSan testing.
- `mesa-airn-hook.patch`: Minimal 3-file patch (`62` LOC) targeting upstream
  Mesa 25.0.x (`src/compiler/spirv/meson.build`, `src/compiler/spirv/spirv_to_nir.c`,
  `src/vulkan/util/vk_physical_device_properties_gen.py`) that intercepts
  `AIRN_MAGIC` at the entry of `spirv_to_nir()` (covering RADV, ANV, NVK,
  Turnip, PanVK, V3DV, and Lavapipe) and appends `airn/1` to `driverInfo` in
  `vk_common_GetPhysicalDeviceProperties2()`.
- `airn_to_nir_test.c`, `airn_mesa_build_test.c`, `test_mesa_nir_stub.h`:
  Host ASan+UBSan verification suites validating real Apple Metal kernels and
  600 mutated/truncated inputs.

## Host Verification (ASan + UBSan)

```sh
make airn-c-test
```

## Building Inside Upstream Mesa 25.0.x

1. Copy `airn_format.h`, `airn_nir_emit.h`, and `airn_to_nir.c` into
   `<mesa>/src/compiler/spirv/`.
2. Apply the hook patch:
   ```sh
   git -C <mesa> apply /path/to/air2/mesa/mesa-airn-hook.patch
   ```
3. Build Mesa normally with Meson/Ninja (`-Dvulkan-drivers=amd,freedreno,panfrost,...`).
   On Mesa 25.3+, define `-DAIRN_USE_MESA_SHADER_STAGE=1` for `mesa_shader_stage`.
   In Mesa debug builds (`-Db_ndebug=false`) on drivers that go through
   `src/vulkan/runtime/vk_nir.c`, also allow `AIRN_MAGIC` alongside
   `SPIR_V_MAGIC_NUMBER` in `vk_spirv_version()` / `vk_spirv_to_nir()` debug
   assertions.
