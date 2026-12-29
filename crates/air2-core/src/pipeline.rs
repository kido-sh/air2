// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Hub-and-spoke compiler pipeline traits and reusable thread-safe [`CompilerContext`].
//!
//! `air2` centers all compilation around Apple AIR bitcode and `.metallib` archives.
//! External source/IR frontends (MSL, PTX, ROCm bitcode, or custom formats `>= 0x10000`)
//! register via [`Frontend`] and lower into AIR, immediately inheriting every registered
//! [`Backend`] target (SPIR-V, WGSL, or custom codegen targets).

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use crate::caps::TargetCaps;
use crate::error::AirError;

/// Built-in input format ID: Apple `.metallib` container (or Mach-O FAT wrapping MTLB).
pub const INPUT_METALLIB: u32 = 1;
/// Built-in input format ID: Raw Apple AIR LLVM bitcode (or `0x0B17C0DE` wrapped bitcode).
pub const INPUT_AIR_BITCODE: u32 = 2;
/// Reserved input format ID for pluggable MSL source frontends.
pub const INPUT_MSL_SOURCE: u32 = 3;
/// Reserved input format ID for pluggable CUDA PTX / NVVM frontends.
pub const INPUT_CUDA_PTX: u32 = 4;
/// Reserved input format ID for pluggable ROCm / AMDGPU bitcode frontends.
pub const INPUT_ROCM_BC: u32 = 5;
/// First input format ID reserved for caller-defined external frontends.
pub const INPUT_CUSTOM_BASE: u32 = 0x10000;

/// Built-in target format ID: Vulkan 1.3 / SPIR-V 1.6 binary words (little-endian bytes).
pub const TARGET_SPIRV: u32 = 1;
/// Built-in target format ID: Validated WebGPU WGSL UTF-8 source bytes.
pub const TARGET_WGSL: u32 = 2;
/// Built-in target format ID: Vulkan 1.3 GLSL 450 UTF-8 source bytes.
pub const TARGET_GLSL: u32 = 3;
/// Built-in target format ID: Versioned binary AIRN blob for direct NIR decoding.
pub const TARGET_AIRN: u32 = 4;
/// Built-in target format ID: Direct Vulkan 1.3 PhysicalStorageBuffer64 SPIR-V binary.
pub const TARGET_SPIRV_BDA: u32 = 5;
/// First target format ID reserved for caller-defined external backends.
pub const TARGET_CUSTOM_BASE: u32 = 0x10000;

/// Canonical AIRN binary blob magic word (`"AIRN"` little-endian).
pub const AIRN_MAGIC: u32 = 0x4E52_4941;
/// Valid SPIR-V 1.5 version word stored in `word[1]` of AIRN blobs for VkShaderModule passthrough.
pub const AIRN_SPV_COMPAT_VERSION: u32 = 0x0001_0500;

/// Push-constant root descriptor byte size (root_va: u64, num_buffers: u32, flags: u32).
pub const ROOT_PUSH_CONST_BYTES: u32 = 16;
/// Push-constant flag bit indicating dynamic threadgroup base offsets are populated in Root Block.
pub const ROOT_PUSH_FLAG_HAS_TG_BASES: u32 = 1 << 0;
/// Maximum number of buffer slots in the read-only Root Block.
pub const ROOT_BLOCK_MAX_BUFFERS: u32 = 32;
/// Byte size of one buffer entry `{ host_va: u64, byte_len: u64, access: u32, pad[3]: u32 }`.
pub const ROOT_BLOCK_BUF_STRIDE: u32 = 32;
/// Buffer access bit: readable.
pub const ROOT_BUF_ACCESS_READ: u32 = 1 << 0;
/// Buffer access bit: writable / atomic.
pub const ROOT_BUF_ACCESS_WRITE: u32 = 1 << 1;
/// Byte offset of `tg_base[32]` inside the Root Block.
pub const ROOT_BLOCK_TG_BASE_OFF: u32 = 1024;
/// Byte offset of `tg_len[32]` inside the Root Block.
pub const ROOT_BLOCK_TG_LEN_OFF: u32 = 1152;
/// Byte offset of `grid_size[3]` inside the Root Block.
pub const ROOT_BLOCK_GRID_SIZE_OFF: u32 = 1280;
/// Byte offset of `tg_total_bytes` inside the Root Block.
pub const ROOT_BLOCK_TG_TOTAL_OFF: u32 = 1292;
/// Unpadded byte size of the read-only Root Block v1.
pub const ROOT_BLOCK_BYTES: u32 = 1296;
/// 64-byte aligned allocation size of the read-only Root Block.
pub const ROOT_BLOCK_ALIGNED_BYTES: u32 = 1344;
/// Total byte size of Root Block v2 including per-stage Guest-VA directory entries.
pub const ROOT_BLOCK_V2_BYTES: u32 = 1344;
/// Byte offset of the 16B compute Guest-VA table directory inside Root Block v2.
pub const ROOT_VA_DIR_COMPUTE_OFF: u32 = 1296;
/// Byte offset of the 16B vertex Guest-VA table directory inside Root Block v2.
pub const ROOT_VA_DIR_VERTEX_OFF: u32 = 1312;
/// Byte offset of the 16B fragment Guest-VA table directory inside Root Block v2.
pub const ROOT_VA_DIR_FRAGMENT_OFF: u32 = 1328;
/// Byte stride of one stage Guest-VA directory entry `{ table_device_base: u64, count: u32, zero: u32 }`.
pub const ROOT_VA_DIR_STRIDE: u32 = 16;
/// Byte stride of one sorted Guest-VA table entry `{ guest_base: u64, device_base: u64, byte_len: u64, access: u32, zero: u32 }`.
pub const GUEST_VA_ENTRY_STRIDE: u32 = 32;
/// Graphics push-constant root descriptor byte size (16B vertex + 16B fragment).
pub const ROOT_PUSH_CONST_GFX_BYTES: u32 = 32;
/// Byte offset of vertex Root Push block inside graphics PushConstants.
pub const ROOT_PUSH_VERTEX_OFF: u32 = 0;
/// Byte offset of fragment Root Push block inside graphics PushConstants.
pub const ROOT_PUSH_FRAGMENT_OFF: u32 = 16;

/// Universal 4-set Vulkan layout descriptor set indices for `TARGET_SPIRV_BDA`.
pub const BDA_SET_PUSH_SSBO: u32 = 0;
pub const BDA_SET_RING_INPUT: u32 = 1;
pub const BDA_SET_TEXTURES: u32 = 2;
pub const BDA_SET_ACCEL_STRUCT: u32 = 3;
/// Fragment Push-SSBO binding base inside Set 0 (bindings 16..31).
pub const BDA_GFX_FRAG_SSBO_BASE: u32 = 16;
/// Maximum Push-SSBO slots per graphics stage (vertex 0..15, fragment 16..31).
pub const BDA_GFX_MAX_STAGE_SSBOS: u32 = 16;

/// Reflection flags reported in `air2_graphics_info_t.shader_flags`.
pub const SHADER_FLAG_USES_SUBGROUPS: u32 = 1 << 0;
pub const SHADER_FLAG_USES_GUEST_VA_TABLE: u32 = 1 << 1;
pub const SHADER_FLAG_USES_VFT: u32 = 1 << 2;
pub const SHADER_FLAG_USES_RAY_QUERY: u32 = 1 << 3;
pub const SHADER_FLAG_USES_FBFETCH: u32 = 1 << 4;
pub const SHADER_FLAG_USES_CLIP_DISTANCE: u32 = 1 << 5;
pub const SHADER_FLAG_USES_VERTEX_STORES: u32 = 1 << 6;

/// Intermediate Apple AIR payload returned by a [`Frontend`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AirPayload {
    /// Output bytes (either `.metallib` or raw AIR bitcode).
    pub data: Vec<u8>,
    /// Must be either [`INPUT_METALLIB`] or [`INPUT_AIR_BITCODE`].
    pub format: u32,
}

/// Compiled target shader artifact and reflection metadata returned by a [`Backend`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledOutput {
    /// Target binary or UTF-8 source bytes (SPIR-V words as LE bytes or WGSL text).
    pub bytes: Vec<u8>,
    /// Target format identifier (e.g. [`TARGET_SPIRV`] or [`TARGET_WGSL`]).
    pub target_format: u32,
    /// Bitmask of referenced Metal buffer binding slots (`0..31`).
    pub binding_mask: u32,
    /// Bitmask of read-only buffer binding slots (`0..31`).
    pub readonly_mask: u32,
    /// Effective workgroup size if statically resolved (`[0, 0, 0]` for runtime SpecId sizing).
    pub workgroup_size: [u32; 3],
    /// Compiled shader entry point name.
    pub entry_point: String,
}

/// Pluggable frontend lowering an external shader source or IR format into Apple AIR.
pub trait Frontend: Send + Sync {
    /// Human-readable frontend identifier.
    fn name(&self) -> &str;

    /// Input format ID handled by this frontend.
    fn input_format(&self) -> u32;

    /// Lower foreign input bytes into Apple AIR (`.metallib` or raw AIR bitcode).
    fn lower_to_air(&self, input: &[u8], kernel_name: Option<&str>) -> Result<AirPayload, AirError>;
}

/// Pluggable backend compiling Apple AIR into a target shader format.
pub trait Backend: Send + Sync {
    /// Human-readable backend identifier.
    fn name(&self) -> &str;

    /// Target format ID produced by this backend.
    fn target_format(&self) -> u32;

    /// Compile Apple AIR (`INPUT_METALLIB` or `INPUT_AIR_BITCODE`) into target output.
    fn compile_air(
        &self,
        air: &[u8],
        input_format: u32,
        kernel_name: &str,
        caps: &TargetCaps,
    ) -> Result<CompiledOutput, AirError>;
}

/// Thread-safe reusable compilation session holding registered frontends and backends.
#[derive(Default)]
pub struct CompilerContext {
    frontends: RwLock<HashMap<u32, Arc<dyn Frontend>>>,
    backends: RwLock<HashMap<u32, Arc<dyn Backend>>>,
}

impl CompilerContext {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register or replace a pluggable frontend for its declared `input_format`.
    pub fn register_frontend(&self, frontend: Arc<dyn Frontend>) -> Result<(), AirError> {
        let fmt = frontend.input_format();
        if fmt == 0 {
            return Err(AirError::InvalidInput(
                "frontend input_format must be non-zero".to_string(),
            ));
        }
        let mut map = self
            .frontends
            .write()
            .map_err(|_| AirError::Backend("frontend registry lock poisoned".to_string()))?;
        map.insert(fmt, frontend);
        Ok(())
    }

    /// Register or replace a backend for its declared `target_format`.
    pub fn register_backend(&self, backend: Arc<dyn Backend>) -> Result<(), AirError> {
        let fmt = backend.target_format();
        if fmt == 0 {
            return Err(AirError::InvalidInput(
                "backend target_format must be non-zero".to_string(),
            ));
        }
        let mut map = self
            .backends
            .write()
            .map_err(|_| AirError::Backend("backend registry lock poisoned".to_string()))?;
        map.insert(fmt, backend);
        Ok(())
    }

    /// Check whether a frontend is registered for `input_format`.
    pub fn has_frontend(&self, input_format: u32) -> bool {
        self.frontends
            .read()
            .map(|m| m.contains_key(&input_format))
            .unwrap_or(false)
    }

    /// Check whether a backend is registered for `target_format`.
    pub fn has_backend(&self, target_format: u32) -> bool {
        self.backends
            .read()
            .map(|m| m.contains_key(&target_format))
            .unwrap_or(false)
    }

    /// Invoke a registered frontend for `input_format`, if any, returning its emitted AIR payload.
    pub fn lower_with_frontend(
        &self,
        input: &[u8],
        input_format: u32,
        kernel_name: &str,
    ) -> Result<Option<AirPayload>, AirError> {
        let maybe_frontend = {
            let map = self
                .frontends
                .read()
                .map_err(|_| AirError::Backend("frontend registry lock poisoned".to_string()))?;
            map.get(&input_format).cloned()
        };
        let Some(frontend) = maybe_frontend else {
            return Ok(None);
        };
        let air = frontend.lower_to_air(input, Some(kernel_name))?;
        if air.format != INPUT_METALLIB && air.format != INPUT_AIR_BITCODE {
            return Err(AirError::Backend(format!(
                "frontend '{}' emitted invalid AIR format 0x{:x}",
                frontend.name(),
                air.format
            )));
        }
        Ok(Some(air))
    }

    /// Compile any supported input format to any registered target format in one call.
    ///
    /// Built-in AIR inputs (`INPUT_METALLIB`, `INPUT_AIR_BITCODE`) pass directly to the
    /// requested backend unless overridden by a registered frontend. Non-AIR input formats
    /// require a registered [`Frontend`] and return [`AirError::NoFrontend`] if absent.
    pub fn compile(
        &self,
        input: &[u8],
        input_format: u32,
        target_format: u32,
        kernel_name: &str,
        caps: &TargetCaps,
    ) -> Result<CompiledOutput, AirError> {
        if input.is_empty() {
            return Err(AirError::InvalidInput("input buffer is empty".to_string()));
        }
        if kernel_name.is_empty() {
            return Err(AirError::InvalidInput("kernel name is empty".to_string()));
        }
        caps.validate()?;

        let backend = {
            let map = self
                .backends
                .read()
                .map_err(|_| AirError::Backend("backend registry lock poisoned".to_string()))?;
            map.get(&target_format)
                .cloned()
                .ok_or(AirError::NoBackend(target_format))?
        };

        let is_builtin_air = input_format == INPUT_METALLIB || input_format == INPUT_AIR_BITCODE;
        let maybe_frontend = {
            let map = self
                .frontends
                .read()
                .map_err(|_| AirError::Backend("frontend registry lock poisoned".to_string()))?;
            map.get(&input_format).cloned()
        };

        if let Some(frontend) = maybe_frontend {
            let air = frontend.lower_to_air(input, Some(kernel_name))?;
            if air.format != INPUT_METALLIB && air.format != INPUT_AIR_BITCODE {
                return Err(AirError::Backend(format!(
                    "frontend '{}' emitted invalid AIR format 0x{:x}",
                    frontend.name(),
                    air.format
                )));
            }
            return backend.compile_air(&air.data, air.format, kernel_name, caps);
        }

        if !is_builtin_air {
            return Err(AirError::NoFrontend(input_format));
        }

        backend.compile_air(input, input_format, kernel_name, caps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockFrontend {
        fmt: u32,
    }

    impl Frontend for MockFrontend {
        fn name(&self) -> &str {
            "mock-custom-frontend"
        }

        fn input_format(&self) -> u32 {
            self.fmt
        }

        fn lower_to_air(
            &self,
            input: &[u8],
            _kernel_name: Option<&str>,
        ) -> Result<AirPayload, AirError> {
            let mut bc = crate::metallib::RAW_BC_MAGIC.to_vec();
            bc.extend_from_slice(input);
            Ok(AirPayload {
                data: bc,
                format: INPUT_AIR_BITCODE,
            })
        }
    }

    struct MockBackend;

    impl Backend for MockBackend {
        fn name(&self) -> &str {
            "mock-wgsl-backend"
        }

        fn target_format(&self) -> u32 {
            TARGET_WGSL
        }

        fn compile_air(
            &self,
            air: &[u8],
            input_format: u32,
            kernel_name: &str,
            _caps: &TargetCaps,
        ) -> Result<CompiledOutput, AirError> {
            assert_eq!(input_format, INPUT_AIR_BITCODE);
            assert_eq!(&air[..4], &crate::metallib::RAW_BC_MAGIC);
            Ok(CompiledOutput {
                bytes: format!("@compute fn {kernel_name}() {{}}").into_bytes(),
                target_format: TARGET_WGSL,
                binding_mask: 0x3,
                readonly_mask: 0x1,
                workgroup_size: [64, 1, 1],
                entry_point: kernel_name.to_string(),
            })
        }
    }

    #[test]
    fn context_routes_custom_frontend_and_rejects_unregistered_format() {
        let ctx = CompilerContext::new();
        ctx.register_backend(Arc::new(MockBackend)).unwrap();
        let caps = TargetCaps::default();

        // Unregistered foreign format returns NoFrontend.
        let err = ctx
            .compile(b"kernel void k(){}", INPUT_MSL_SOURCE, TARGET_WGSL, "k", &caps)
            .unwrap_err();
        assert_eq!(err, AirError::NoFrontend(INPUT_MSL_SOURCE));

        // Register custom frontend and verify single-shot compile pipeline.
        let custom_fmt = INPUT_CUSTOM_BASE + 1;
        ctx.register_frontend(Arc::new(MockFrontend { fmt: custom_fmt }))
            .unwrap();
        assert!(ctx.has_frontend(custom_fmt));
        assert!(ctx.has_backend(TARGET_WGSL));

        let out = ctx
            .compile(b"payload", custom_fmt, TARGET_WGSL, "my_kernel", &caps)
            .unwrap();
        assert_eq!(out.target_format, TARGET_WGSL);
        assert_eq!(out.binding_mask, 0x3);
        assert_eq!(out.readonly_mask, 0x1);
        assert_eq!(
            String::from_utf8(out.bytes).unwrap(),
            "@compute fn my_kernel() {}"
        );
    }
}
