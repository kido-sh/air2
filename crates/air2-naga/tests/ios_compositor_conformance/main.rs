// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Clean-room iOS / Apple GPU compositor conformance matrix covering:
//! - Framebuffer fetch (`[[color(n)]]`) and memoryless / transient attachment readback
//! - Metal tile / `threadgroup_imageblock` fail-closed capability gating
//! - Extended-range `XR10` (`BGR10_XR` / `BGRA10_XR`) and 2-plane `YCbCr` (`NV12` / `P010`)
//! - CoreAnimation-style compute blur, backdrop subgroup reduction, downsample blur, and
//!   compressed CG image sampling shaders
//! - Cross-profile SPIR-V (`naga` + `spirv-val --target-env vulkan1.3`) and WGSL validation
//!   across all eight GPU driver quirk families.

mod builder;
mod profiles;
mod spv;

use air2_core::quirks::GpuQuirkFlags;
use air2_core::refusal::{
    validate_pixel_format_support, MetalPixelFormatClass, RefusalReason, AIR_ADDR_SPACE_IMAGEBLOCK,
};
use air2_core::{
    parse_air_entry, SamplerAddressMode, ShaderStageKind, SubgroupMatrixTier, TargetCaps,
};
use air2_lower::{lower_air_to_lir, AirLowerOptions, PointerModel};
use air2_naga::{
    compile_metallib_shader_to_spirv, compile_metallib_shader_to_wgsl, lower_shader,
    storage_format_from_mtl_pixel_format_checked, to_spirv, to_wgsl, CompileOptions,
    INPUT_ATT_BINDING_BASE, SAMPLER_BINDING_BASE, TEXTURE_BINDING_BASE,
};

use builder::{
    build_atomic_cmpxchg_compute_air, build_ca_backdrop_subgroup_compute_air,
    build_ca_compute_blur_air, build_ca_downsample_compute_air,
    build_compressed_cg_image_sample_fs_air, build_fragment_subgroup_air,
    build_i64_atomic_compute_air, build_i64_llvm_atomic_inst_air,
    build_imageblock_intrinsic_kernel_air, build_imageblock_param_fragment_air,
    build_liquid_glass_fbfetch_air, build_many_storage_buffers_compute_air,
    build_quirk_sentinel_compute_air, build_tile_entry_air, build_vertex_buffer_store_air,
    build_xr10_extended_range_fragment_air, build_ycbcr_2plane_fragment_air,
};
use profiles::{all_gpu_profiles, find_profile};
use spv::{
    spv_has_capability, spv_has_decoration, spv_has_group_non_uniform_opcode, spv_has_opcode,
    spv_has_subpass_data, validate_spirv_roundtrip, validate_wgsl_source,
};

const COMPOSITOR_METALLIB: &[u8] = include_bytes!("../fixtures/real_compositor_shaders.metallib");

#[test]
fn framebuffer_fetch_and_memoryless_attachment_readback_across_profiles() {
    let profiles = all_gpu_profiles();
    let glass_air = build_liquid_glass_fbfetch_air();

    for p in &profiles {
        if p.is_webgpu {
            let opts = p.wgsl_options([64, 1, 1]);
            let lowered = lower_shader(
                &glass_air,
                "glass_memoryless_fbfetch_fs",
                Some(ShaderStageKind::Fragment),
                &opts,
            )
            .unwrap_or_else(|e| panic!("[{}] glass fbfetch lower failed: {e}", p.name));
            assert_eq!(lowered.graphics.color_input_mask(), 0x3);
            assert_eq!(lowered.graphics.color_output_mask(), 0x3);
            let wgsl = to_wgsl(&lowered).expect("to_wgsl");
            assert!(
                wgsl.contains("@group(1) @binding(64)"),
                "[{}] missing color(0) binding",
                p.name
            );
            assert!(
                wgsl.contains("@group(1) @binding(65)"),
                "[{}] missing color(1) binding",
                p.name
            );
            assert!(
                wgsl.contains("textureLoad("),
                "[{}] missing textureLoad",
                p.name
            );
            validate_wgsl_source(
                &wgsl,
                naga::valid::Capabilities::empty(),
                &format!("glass_fb_{}", p.name),
            );

            // In-repo compositor metallib fixture compiled with Apple's toolchain.
            for shader in ["fbfetch_invert_fs", "fbfetch_dual_fs"] {
                let w = compile_metallib_shader_to_wgsl(
                    COMPOSITOR_METALLIB,
                    shader,
                    Some(ShaderStageKind::Fragment),
                    &opts,
                )
                .unwrap_or_else(|e| panic!("[{}] {shader} WGSL failed: {e}", p.name));
                validate_wgsl_source(
                    &w.wgsl,
                    naga::valid::Capabilities::empty(),
                    &format!("{shader}_{}", p.name),
                );
            }
        } else {
            let opts = p.spirv_options([64, 1, 1]);
            let lowered = lower_shader(
                &glass_air,
                "glass_memoryless_fbfetch_fs",
                Some(ShaderStageKind::Fragment),
                &opts,
            )
            .unwrap_or_else(|e| panic!("[{}] glass fbfetch lower failed: {e}", p.name));
            assert_eq!(lowered.graphics.color_input_mask(), 0x3);
            assert_eq!(
                lowered.graphics.color_inputs[0].binding,
                INPUT_ATT_BINDING_BASE
            );
            assert_eq!(
                lowered.graphics.color_inputs[1].binding,
                INPUT_ATT_BINDING_BASE + 1
            );
            let words = to_spirv(&lowered).expect("to_spirv");
            assert!(
                spv_has_capability(&words, 40),
                "[{}] missing Capability InputAttachment",
                p.name
            );
            assert!(
                spv_has_subpass_data(&words),
                "[{}] missing SubpassData image",
                p.name
            );
            assert!(
                spv_has_decoration(&words, 43, 0),
                "[{}] missing InputAttachmentIndex 0",
                p.name
            );
            assert!(
                spv_has_decoration(&words, 43, 1),
                "[{}] missing InputAttachmentIndex 1",
                p.name
            );
            assert!(
                spv_has_opcode(&words, 98),
                "[{}] missing OpImageRead",
                p.name
            );
            assert!(
                !spv_has_opcode(&words, 95),
                "[{}] residual OpImageFetch on SubpassData",
                p.name
            );
            validate_spirv_roundtrip(
                &words,
                naga::ShaderStage::Fragment,
                &format!("glass_fb_{}", p.name),
            );

            // In-repo compositor metallib fixture compiled with Apple's toolchain.
            for shader in ["fbfetch_invert_fs", "fbfetch_dual_fs"] {
                let s = compile_metallib_shader_to_spirv(
                    COMPOSITOR_METALLIB,
                    shader,
                    Some(ShaderStageKind::Fragment),
                    &opts,
                )
                .unwrap_or_else(|e| panic!("[{}] {shader} SPIR-V failed: {e}", p.name));
                assert!(spv_has_subpass_data(&s.words));
                validate_spirv_roundtrip(
                    &s.words,
                    naga::ShaderStage::Fragment,
                    &format!("{shader}_{}", p.name),
                );
            }
        }
    }

    // Fail-closed refusal when framebuffer fetch is disallowed on both air2-naga and air2-lower.
    let no_fb_naga = CompileOptions {
        allow_framebuffer_fetch: false,
        ..Default::default()
    };
    let err = lower_shader(
        &glass_air,
        "glass_memoryless_fbfetch_fs",
        Some(ShaderStageKind::Fragment),
        &no_fb_naga,
    )
    .unwrap_err();
    assert_eq!(
        err.refusal().map(|r| r.reason),
        Some(RefusalReason::MissingFramebufferFetch)
    );

    let no_fb_lir = AirLowerOptions {
        allow_framebuffer_fetch: false,
        ..Default::default()
    };
    let lir_err = lower_air_to_lir(
        &glass_air,
        "glass_memoryless_fbfetch_fs",
        Some(ShaderStageKind::Fragment),
        &no_fb_lir,
    )
    .unwrap_err();
    assert_eq!(
        lir_err.refusal().map(|r| r.reason),
        Some(RefusalReason::MissingFramebufferFetch)
    );
}

#[test]
fn tile_and_imageblock_shaders_refuse_fail_closed_across_all_backends() {
    let profiles = all_gpu_profiles();
    let tile_air = build_tile_entry_air();
    let ib_param_air =
        build_imageblock_param_fragment_air("air.imageblock", AIR_ADDR_SPACE_IMAGEBLOCK);
    let tile_pos_air = build_imageblock_param_fragment_air("air.pixel_position_in_tile", 0);
    let ib_read_air = build_imageblock_intrinsic_kernel_air("air.read_imageblock_data.v4f16");
    let ib_tile_sz_air = build_imageblock_intrinsic_kernel_air("air.get_tile_size");

    for p in &profiles {
        assert!(
            p.quirks.flags.contains(GpuQuirkFlags::BLOCK_TILE_IMAGEBLOCK),
            "[{}] must mark BLOCK_TILE_IMAGEBLOCK",
            p.name
        );
        let opts = if p.is_webgpu {
            p.wgsl_options([64, 1, 1])
        } else {
            p.spirv_options([64, 1, 1])
        };

        // 1. !air.tile entry point.
        let e1 = lower_shader(&tile_air, "glass_tile_kernel", None, &opts).unwrap_err();
        assert_eq!(
            e1.refusal().map(|r| r.reason),
            Some(RefusalReason::UnsupportedTileImageblock),
            "[{}] !air.tile must refuse with UnsupportedTileImageblock",
            p.name
        );

        // 2. Fragment air.imageblock / addrspace(4) and air.pixel_position_in_tile parameters.
        for (air, label) in [
            (&ib_param_air, "air.imageblock"),
            (&tile_pos_air, "air.pixel_position_in_tile"),
        ] {
            let e2 = lower_shader(
                air,
                "imageblock_param_fs",
                Some(ShaderStageKind::Fragment),
                &opts,
            )
            .unwrap_err();
            assert_eq!(
                e2.refusal().map(|r| r.reason),
                Some(RefusalReason::UnsupportedTileImageblock),
                "[{}] {label} must refuse with UnsupportedTileImageblock",
                p.name
            );
        }

        // 3. Imageblock read and tile-size intrinsics.
        for (air, label) in [
            (&ib_read_air, "read_imageblock"),
            (&ib_tile_sz_air, "get_tile_size"),
        ] {
            let en =
                lower_shader(air, "imageblock_call_cs", Some(ShaderStageKind::Compute), &opts)
                    .unwrap_err();
            assert_eq!(
                en.refusal().map(|r| r.reason),
                Some(RefusalReason::UnsupportedTileImageblock),
                "[{}] {label} must refuse in air2-naga",
                p.name
            );
        }
    }

    // Verify canonical air2-lower LIR path enforces identical fail-closed refusals.
    let lir_opts = AirLowerOptions::from_caps(&TargetCaps::default(), PointerModel::Physical64);
    for (air, name) in [
        (&tile_air, "glass_tile_kernel"),
        (&ib_param_air, "imageblock_param_fs"),
        (&tile_pos_air, "imageblock_param_fs"),
        (&ib_read_air, "imageblock_call_cs"),
        (&ib_tile_sz_air, "imageblock_call_cs"),
    ] {
        let err = lower_air_to_lir(air, name, None, &lir_opts).unwrap_err();
        assert_eq!(
            err.refusal().map(|r| r.reason),
            Some(RefusalReason::UnsupportedTileImageblock),
            "air2-lower must refuse '{name}' with UnsupportedTileImageblock"
        );
    }
}

#[test]
fn extended_range_xr10_tone_mapping_and_pixel_format_gating() {
    let profiles = all_gpu_profiles();
    let xr10_air = build_xr10_extended_range_fragment_air();

    for p in &profiles {
        if p.is_webgpu {
            let opts = p.wgsl_options([64, 1, 1]);
            let lowered = lower_shader(
                &xr10_air,
                "xr10_extended_tone_fs",
                Some(ShaderStageKind::Fragment),
                &opts,
            )
            .unwrap_or_else(|e| panic!("[{}] xr10 lower failed: {e}", p.name));
            let wgsl = to_wgsl(&lowered).expect("to_wgsl");
            assert!(wgsl.contains("diagnostic(off, derivative_uniformity);"));
            validate_wgsl_source(
                &wgsl,
                naga::valid::Capabilities::empty(),
                &format!("xr10_{}", p.name),
            );
        } else {
            let opts = p.spirv_options([64, 1, 1]);
            let lowered = lower_shader(
                &xr10_air,
                "xr10_extended_tone_fs",
                Some(ShaderStageKind::Fragment),
                &opts,
            )
            .unwrap_or_else(|e| panic!("[{}] xr10 lower failed: {e}", p.name));
            assert_eq!(lowered.graphics.textures[0].binding, TEXTURE_BINDING_BASE);
            assert_eq!(lowered.graphics.samplers[0].binding, SAMPLER_BINDING_BASE);
            let words = to_spirv(&lowered).expect("to_spirv");
            validate_spirv_roundtrip(
                &words,
                naga::ShaderStage::Fragment,
                &format!("xr10_{}", p.name),
            );
        }
    }

    // XR10 formats (BGRA10_XR=552, BGRA10_XR_sRGB=553, BGR10_XR=554, BGR10_XR_sRGB=555)
    // must refuse direct WGSL storage mapping with UnsupportedPixelFormat.
    for fmt in [552u32, 553, 554, 555] {
        let err = storage_format_from_mtl_pixel_format_checked(fmt, "xr10_extended_tone_fs")
            .unwrap_err();
        assert_eq!(
            err.refusal().map(|r| r.reason),
            Some(RefusalReason::UnsupportedPixelFormat)
        );
        assert_eq!(
            validate_pixel_format_support(fmt, true, GpuQuirkFlags::NONE, "xr10_extended_tone_fs")
                .unwrap(),
            MetalPixelFormatClass::Xr10
        );
        assert_eq!(
            validate_pixel_format_support(fmt, false, GpuQuirkFlags::NONE, "xr10_extended_tone_fs")
                .unwrap_err()
                .refusal()
                .map(|r| r.reason),
            Some(RefusalReason::UnsupportedPixelFormat)
        );
    }

    // Exact Metal SDK ASTC, D24S8, and WebGPU BC boundaries across quirk profiles.
    let apple = find_profile(&profiles, "apple_honeykrisp");
    let mali = find_profile(&profiles, "mali_g720_r53p0");
    let dawn = find_profile(&profiles, "webgpu_dawn");
    for astc_ldr in [186u32, 190, 192, 200, 204, 208, 210, 218] {
        assert_eq!(
            validate_pixel_format_support(astc_ldr, false, mali.quirks.flags, "astc_check")
                .unwrap(),
            MetalPixelFormatClass::AstcLdr
        );
    }
    for astc_hdr in [222u32, 226, 228, 236] {
        assert_eq!(
            validate_pixel_format_support(astc_hdr, false, mali.quirks.flags, "astc_hdr_check")
                .unwrap_err()
                .refusal()
                .map(|r| r.reason),
            Some(RefusalReason::UnsupportedPixelFormat)
        );
        assert_eq!(
            validate_pixel_format_support(astc_hdr, true, mali.quirks.flags, "astc_hdr_check")
                .unwrap(),
            MetalPixelFormatClass::AstcHdr
        );
    }
    for reserved_gap in [191u32, 209, 227] {
        assert_eq!(
            validate_pixel_format_support(reserved_gap, true, mali.quirks.flags, "reserved_gap")
                .unwrap_err()
                .refusal()
                .map(|r| r.reason),
            Some(RefusalReason::UnsupportedPixelFormat)
        );
    }
    for d24 in [255u32, 262] {
        assert_eq!(
            validate_pixel_format_support(d24, false, apple.quirks.flags, "apple_d24")
                .unwrap_err()
                .refusal()
                .map(|r| r.reason),
            Some(RefusalReason::UnsupportedPixelFormat)
        );
    }
    for bc in [130u32, 152] {
        assert_eq!(
            validate_pixel_format_support(bc, false, dawn.quirks.flags, "webgpu_bc")
                .unwrap_err()
                .refusal()
                .map(|r| r.reason),
            Some(RefusalReason::UnsupportedPixelFormat)
        );
    }
}

#[test]
fn two_plane_ycbcr_nv12_and_p010_sampling_and_bt709_conversion() {
    let profiles = all_gpu_profiles();
    let ycbcr_air = build_ycbcr_2plane_fragment_air();

    for p in &profiles {
        if p.is_webgpu {
            let opts = p.wgsl_options([64, 1, 1]);
            let lowered = lower_shader(
                &ycbcr_air,
                "ycbcr_2p_bt709_fs",
                Some(ShaderStageKind::Fragment),
                &opts,
            )
            .unwrap_or_else(|e| panic!("[{}] ycbcr lower failed: {e}", p.name));
            assert_eq!(lowered.graphics.texture_mask(), 0x3);
            assert_eq!(lowered.graphics.sampler_mask(), 0x1);
            let wgsl = to_wgsl(&lowered).expect("to_wgsl");
            assert!(wgsl.contains("@group(1) @binding(32)"));
            assert!(wgsl.contains("@group(1) @binding(33)"));
            assert!(wgsl.contains("@group(1) @binding(48)"));
            validate_wgsl_source(
                &wgsl,
                naga::valid::Capabilities::empty(),
                &format!("ycbcr_{}", p.name),
            );
        } else {
            let opts = p.spirv_options([64, 1, 1]);
            let lowered = lower_shader(
                &ycbcr_air,
                "ycbcr_2p_bt709_fs",
                Some(ShaderStageKind::Fragment),
                &opts,
            )
            .unwrap_or_else(|e| panic!("[{}] ycbcr lower failed: {e}", p.name));
            assert_eq!(lowered.graphics.texture_mask(), 0x3);
            assert_eq!(lowered.graphics.sampler_mask(), 0x1);
            let words = to_spirv(&lowered).expect("to_spirv");
            assert!(spv_has_decoration(&words, 33, TEXTURE_BINDING_BASE));
            assert!(spv_has_decoration(&words, 33, TEXTURE_BINDING_BASE + 1));
            assert!(spv_has_decoration(&words, 33, SAMPLER_BINDING_BASE));
            validate_spirv_roundtrip(
                &words,
                naga::ShaderStage::Fragment,
                &format!("ycbcr_{}", p.name),
            );
        }
    }

    // 2-plane YCbCr formats (NV12=500, P010=505) require multi-plane view lowering.
    for fmt in [500u32, 505] {
        assert_eq!(
            storage_format_from_mtl_pixel_format_checked(fmt, "ycbcr_2p_bt709_fs")
                .unwrap_err()
                .refusal()
                .map(|r| r.reason),
            Some(RefusalReason::UnsupportedPixelFormat)
        );
        assert_eq!(
            validate_pixel_format_support(fmt, true, GpuQuirkFlags::NONE, "ycbcr_2p_bt709_fs")
                .unwrap(),
            MetalPixelFormatClass::YCbCr2Plane
        );
        assert_eq!(
            validate_pixel_format_support(fmt, false, GpuQuirkFlags::NONE, "ycbcr_2p_bt709_fs")
                .unwrap_err()
                .refusal()
                .map(|r| r.reason),
            Some(RefusalReason::UnsupportedPixelFormat)
        );
    }
}

#[test]
fn coreanimation_compute_blur_backdrop_downsample_and_cg_image_sampling() {
    let profiles = all_gpu_profiles();
    let blur_air = build_ca_compute_blur_air(256); // 4 KiB shared tile (fits 16 KiB V3D/WebGPU)
    let backdrop_air = build_ca_backdrop_subgroup_compute_air();
    let downsample_air = build_ca_downsample_compute_air();
    let cg_fs_air = build_compressed_cg_image_sample_fs_air();

    // Verify decoded constexpr sampler state on the 2x2 downsample shader.
    let ds_entry = parse_air_entry(
        &downsample_air,
        "ca_downsample_2x2_cs",
        Some(ShaderStageKind::Compute),
    )
    .expect("parse downsample entry");
    assert_eq!(ds_entry.constexpr_samplers.len(), 1);
    assert_eq!(
        ds_entry.constexpr_samplers[0]
            .state
            .expect("decoded constexpr sampler state")
            .address,
        [SamplerAddressMode::ClampToEdge; 3]
    );

    for p in &profiles {
        // 1. Separable Gaussian Compute Blur (shared tile + wg barrier + storage image write).
        if p.is_webgpu {
            let opts = p.wgsl_options([16, 16, 1]);
            let lowered = lower_shader(
                &blur_air,
                "ca_gaussian_blur_cs",
                Some(ShaderStageKind::Compute),
                &opts,
            )
            .unwrap_or_else(|e| panic!("[{}] blur WGSL lower failed: {e}", p.name));
            let wgsl = to_wgsl(&lowered).expect("to_wgsl");
            assert!(
                wgsl.contains("workgroupBarrier()"),
                "[{}] missing workgroupBarrier",
                p.name
            );
            assert!(
                wgsl.contains("textureStore("),
                "[{}] missing textureStore",
                p.name
            );
            validate_wgsl_source(
                &wgsl,
                naga::valid::Capabilities::empty(),
                &format!("blur_{}", p.name),
            );
        } else {
            let opts = p.spirv_options([16, 16, 1]);
            let lowered = lower_shader(
                &blur_air,
                "ca_gaussian_blur_cs",
                Some(ShaderStageKind::Compute),
                &opts,
            )
            .unwrap_or_else(|e| panic!("[{}] blur SPIR-V lower failed: {e}", p.name));
            let words = to_spirv(&lowered).expect("to_spirv");
            if p.quirks
                .flags
                .contains(GpuQuirkFlags::REQUIRE_EXPLICIT_STORAGE_IMAGE_FORMAT)
            {
                assert!(
                    !spv_has_capability(&words, 55),
                    "[{}] blur SPIR-V must not emit StorageImageReadWithoutFormat (55)",
                    p.name
                );
            }
            validate_spirv_roundtrip(
                &words,
                naga::ShaderStage::Compute,
                &format!("blur_{}", p.name),
            );
        }

        // 2. Backdrop Compute Subgroup Reduction.
        if p.is_webgpu {
            let mut opts = p.wgsl_options([64, 1, 1]);
            if p.name == "webgpu_dawn" {
                opts.matrix_tier = SubgroupMatrixTier::Subgroups;
            }
            let lowered = lower_shader(
                &backdrop_air,
                "ca_backdrop_reduce_cs",
                Some(ShaderStageKind::Compute),
                &opts,
            )
            .unwrap_or_else(|e| panic!("[{}] backdrop WGSL lower failed: {e}", p.name));
            let wgsl = to_wgsl(&lowered).expect("to_wgsl");
            if p.name == "safari_webkit" {
                assert!(
                    !wgsl.contains("enable subgroups;"),
                    "Safari WebKit Baseline must not emit `enable subgroups;`"
                );
                assert!(
                    wgsl.contains("workgroupBarrier()"),
                    "Safari WebKit Baseline must emulate subgroup reduction via workgroupBarrier()"
                );
                assert!(
                    !wgsl.contains("atomicCompareExchangeWeak"),
                    "Safari WebKit must not emit atomicCompareExchangeWeak"
                );
                validate_wgsl_source(&wgsl, naga::valid::Capabilities::empty(), "backdrop_safari");
            } else {
                assert!(
                    wgsl.contains("enable subgroups;"),
                    "Dawn subgroup tier must emit enable subgroups"
                );
                validate_wgsl_source(
                    &wgsl,
                    naga::valid::Capabilities::SUBGROUP,
                    &format!("backdrop_{}", p.name),
                );
            }
        } else {
            let opts = p.spirv_options([64, 1, 1]);
            let lowered = lower_shader(
                &backdrop_air,
                "ca_backdrop_reduce_cs",
                Some(ShaderStageKind::Compute),
                &opts,
            )
            .unwrap_or_else(|e| panic!("[{}] backdrop SPIR-V lower failed: {e}", p.name));
            let words = to_spirv(&lowered).expect("to_spirv");
            if p.caps.subgroup_size == 32 && p.caps.subgroup_ops != 0 {
                assert!(
                    spv_has_group_non_uniform_opcode(&words),
                    "[{}] 32-lane backdrop SPIR-V must emit OpGroupNonUniform* instructions",
                    p.name
                );
            } else {
                // Non-32-lane GPUs (16-lane Mali/V3D, 64-lane GCN/Adreno) emulate 32-lane
                // Metal simdgroups via workgroup shared memory and OpControlBarrier (224).
                assert!(
                    spv_has_opcode(&words, 224),
                    "[{}] non-32-lane backdrop SPIR-V must emit OpControlBarrier (224)",
                    p.name
                );
            }
            validate_spirv_roundtrip(
                &words,
                naga::ShaderStage::Compute,
                &format!("backdrop_{}", p.name),
            );
        }

        // 3. 2x2 Downsample Compute with constexpr ClampToEdge sampler.
        if p.is_webgpu {
            let opts = p.wgsl_options([8, 8, 1]);
            let lowered = lower_shader(
                &downsample_air,
                "ca_downsample_2x2_cs",
                Some(ShaderStageKind::Compute),
                &opts,
            )
            .unwrap_or_else(|e| panic!("[{}] downsample WGSL lower failed: {e}", p.name));
            assert_eq!(lowered.graphics.samplers.len(), 1);
            assert!(lowered.graphics.samplers[0].is_constexpr);
            let wgsl = to_wgsl(&lowered).expect("to_wgsl");
            validate_wgsl_source(
                &wgsl,
                naga::valid::Capabilities::empty(),
                &format!("downsample_{}", p.name),
            );
        } else {
            let opts = p.spirv_options([8, 8, 1]);
            let lowered = lower_shader(
                &downsample_air,
                "ca_downsample_2x2_cs",
                Some(ShaderStageKind::Compute),
                &opts,
            )
            .unwrap_or_else(|e| panic!("[{}] downsample SPIR-V lower failed: {e}", p.name));
            let words = to_spirv(&lowered).expect("to_spirv");
            validate_spirv_roundtrip(
                &words,
                naga::ShaderStage::Compute,
                &format!("downsample_{}", p.name),
            );
        }

        // 4. Compressed CG Image Sampling Fragment (half4 derivatives + discard).
        if p.is_webgpu {
            let opts = p.wgsl_options([64, 1, 1]);
            let lowered = lower_shader(
                &cg_fs_air,
                "cg_compressed_image_fs",
                Some(ShaderStageKind::Fragment),
                &opts,
            )
            .unwrap_or_else(|e| panic!("[{}] cg_image WGSL lower failed: {e}", p.name));
            let wgsl = to_wgsl(&lowered).expect("to_wgsl");
            assert!(wgsl.contains("diagnostic(off, derivative_uniformity);"));
            assert!(wgsl.contains("dpdx(") && wgsl.contains("dpdy(") && wgsl.contains("discard;"));
            validate_wgsl_source(
                &wgsl,
                naga::valid::Capabilities::empty(),
                &format!("cg_img_{}", p.name),
            );
        } else {
            let opts = p.spirv_options([64, 1, 1]);
            let lowered = lower_shader(
                &cg_fs_air,
                "cg_compressed_image_fs",
                Some(ShaderStageKind::Fragment),
                &opts,
            )
            .unwrap_or_else(|e| panic!("[{}] cg_image SPIR-V lower failed: {e}", p.name));
            let words = to_spirv(&lowered).expect("to_spirv");
            assert!(
                spv_has_opcode(&words, 207),
                "[{}] cg_image SPIR-V missing OpDPdx (207)",
                p.name
            );
            assert!(
                spv_has_opcode(&words, 252) || spv_has_opcode(&words, 238),
                "[{}] cg_image SPIR-V missing OpKill (252) / OpDemoteToHelperInvocation (238)",
                p.name
            );
            validate_spirv_roundtrip(
                &words,
                naga::ShaderStage::Fragment,
                &format!("cg_img_{}", p.name),
            );
        }
    }

    // Verify ASTC LDR / BC quirk gating across hardware vs fallback targets.
    let radv = find_profile(&profiles, "radv_sg32");
    let nvidia = find_profile(&profiles, "nvidia_desktop");
    let mali = find_profile(&profiles, "mali_g720_r53p0");
    let v3d = find_profile(&profiles, "v3d_rpi5");
    let apple = find_profile(&profiles, "apple_honeykrisp");
    let turnip = find_profile(&profiles, "adreno_turnip");

    for hw_astc in [mali, v3d, apple, turnip] {
        assert_eq!(
            validate_pixel_format_support(
                186,
                false,
                hw_astc.quirks.flags,
                "cg_compressed_image_fs"
            )
            .unwrap(),
            MetalPixelFormatClass::AstcLdr,
            "[{}] must support ASTC LDR natively",
            hw_astc.name
        );
    }
    for no_astc in [radv, nvidia] {
        assert_eq!(
            validate_pixel_format_support(
                186,
                false,
                no_astc.quirks.flags,
                "cg_compressed_image_fs"
            )
            .unwrap_err()
            .refusal()
            .map(|r| r.reason),
            Some(RefusalReason::UnsupportedPixelFormat),
            "[{}] must refuse ASTC LDR when fallback is disabled",
            no_astc.name
        );
        assert_eq!(
            validate_pixel_format_support(
                186,
                true,
                no_astc.quirks.flags,
                "cg_compressed_image_fs"
            )
            .unwrap(),
            MetalPixelFormatClass::AstcLdr
        );
    }
    assert_eq!(
        validate_pixel_format_support(130, false, v3d.quirks.flags, "cg_compressed_image_fs")
            .unwrap_err()
            .refusal()
            .map(|r| r.reason),
        Some(RefusalReason::UnsupportedPixelFormat),
        "V3D must refuse BC1 natively without decode fallback"
    );
}

#[test]
fn cross_profile_quirk_and_refusal_conformance_matrix() {
    let profiles = all_gpu_profiles();
    let v3d = find_profile(&profiles, "v3d_rpi5");
    let safari = find_profile(&profiles, "safari_webkit");
    let dawn = find_profile(&profiles, "webgpu_dawn");
    let mali_g720 = find_profile(&profiles, "mali_g720_r53p0");
    let mali_panvk = find_profile(&profiles, "mali_panvk");
    let radv = find_profile(&profiles, "radv_sg32");
    let radv_gcn = find_profile(&profiles, "radv_gcn_polaris");
    let nvidia = find_profile(&profiles, "nvidia_desktop");

    // 0. Verify RADV GCN Polaris auto-resolves to 64-lane without manual subgroup override.
    assert!(radv_gcn
        .quirks
        .flags
        .contains(GpuQuirkFlags::CLAMP_SUBGROUP_SIZE_64));
    assert_eq!(radv_gcn.caps.subgroup_size, 64);

    // 1. clip_distance: passes on RADV/NVIDIA, refuses cleanly with MissingClipDistance
    //    on Mali/V3D SPIR-V and on WebGPU (Safari + Dawn) WGSL.
    for ok_p in [radv, nvidia] {
        let spv = compile_metallib_shader_to_spirv(
            COMPOSITOR_METALLIB,
            "clip_halfplane_vs",
            Some(ShaderStageKind::Vertex),
            &ok_p.spirv_options([64, 1, 1]),
        )
        .unwrap_or_else(|e| panic!("[{}] clip_halfplane_vs failed: {e}", ok_p.name));
        validate_spirv_roundtrip(
            &spv.words,
            naga::ShaderStage::Vertex,
            &format!("clip_{}", ok_p.name),
        );
    }
    for refuse_p in [mali_panvk, mali_g720, v3d] {
        let err = compile_metallib_shader_to_spirv(
            COMPOSITOR_METALLIB,
            "clip_halfplane_vs",
            Some(ShaderStageKind::Vertex),
            &refuse_p.spirv_options([64, 1, 1]),
        )
        .unwrap_err();
        assert_eq!(
            err.refusal().map(|r| r.reason),
            Some(RefusalReason::MissingClipDistance),
            "[{}] must refuse clip_distance with MissingClipDistance",
            refuse_p.name
        );
    }
    for webgpu_p in [safari, dawn] {
        let err = compile_metallib_shader_to_wgsl(
            COMPOSITOR_METALLIB,
            "clip_halfplane_vs",
            Some(ShaderStageKind::Vertex),
            &webgpu_p.wgsl_options([64, 1, 1]),
        )
        .unwrap_err();
        assert_eq!(
            err.refusal().map(|r| r.reason),
            Some(RefusalReason::MissingClipDistance),
            "[{}] WebGPU must refuse clip_distance with MissingClipDistance",
            webgpu_p.name
        );
    }

    // 2. stencil_export: refuses cleanly with MissingStencilExport unless enabled.
    let st_err = compile_metallib_shader_to_spirv(
        COMPOSITOR_METALLIB,
        "stencil_export_fs",
        Some(ShaderStageKind::Fragment),
        &radv.spirv_options([64, 1, 1]),
    )
    .unwrap_err();
    assert_eq!(
        st_err.refusal().map(|r| r.reason),
        Some(RefusalReason::MissingStencilExport)
    );
    let mut st_opts = radv.spirv_options([64, 1, 1]);
    st_opts.allow_stencil_export = true;
    let st_ok = compile_metallib_shader_to_spirv(
        COMPOSITOR_METALLIB,
        "stencil_export_fs",
        Some(ShaderStageKind::Fragment),
        &st_opts,
    )
    .expect("stencil export enabled");
    validate_spirv_roundtrip(&st_ok.words, naga::ShaderStage::Fragment, "stencil_radv");

    // 3. Vertex storage buffer stores: passes on RADV (allow_vertex_stores == true),
    //    refused cleanly on Mali PanVK, V3D 7.1, and WebGPU.
    let vs_store_air = build_vertex_buffer_store_air();
    let vs_store_radv = lower_shader(
        &vs_store_air,
        "vertex_store_vs",
        Some(ShaderStageKind::Vertex),
        &radv.spirv_options([64, 1, 1]),
    )
    .expect("vertex_store_vs must pass on RADV with vertexPipelineStoresAndAtomics");
    validate_spirv_roundtrip(
        &to_spirv(&vs_store_radv).expect("spv"),
        naga::ShaderStage::Vertex,
        "vs_store_radv",
    );
    for refuse_p in [mali_panvk, v3d, safari, dawn] {
        let opts = if refuse_p.is_webgpu {
            refuse_p.wgsl_options([64, 1, 1])
        } else {
            refuse_p.spirv_options([64, 1, 1])
        };
        let err = lower_shader(
            &vs_store_air,
            "vertex_store_vs",
            Some(ShaderStageKind::Vertex),
            &opts,
        )
        .unwrap_err();
        assert_eq!(
            err.refusal().map(|r| r.reason),
            Some(RefusalReason::MissingVertexStores),
            "[{}] must refuse vertex buffer store with MissingVertexStores",
            refuse_p.name
        );
    }

    // 4. Fragment subgroup op under Safari WebKit (DISABLE_SUBGROUPS): refuses with MissingSubgroupOps.
    let frag_sg_air = build_fragment_subgroup_air();
    let sg_err = lower_shader(
        &frag_sg_air,
        "frag_subgroup_sum_fs",
        Some(ShaderStageKind::Fragment),
        &safari.wgsl_options([64, 1, 1]),
    )
    .unwrap_err();
    assert_eq!(
        sg_err.refusal().map(|r| r.reason),
        Some(RefusalReason::MissingSubgroupOps)
    );

    // 5. Workgroup shared memory limit (20 KiB tile): passes on RADV (32 KiB), refuses on V3D/WebGPU (16 KiB).
    let blur_20k = build_ca_compute_blur_air(1280); // 1280 * 16 = 20480 bytes
    let ok_20k = lower_shader(
        &blur_20k,
        "ca_gaussian_blur_cs",
        Some(ShaderStageKind::Compute),
        &radv.spirv_options([16, 16, 1]),
    )
    .expect("20 KiB tile must fit on RADV 32 KiB");
    let words_20k = to_spirv(&ok_20k).expect("to_spirv");
    validate_spirv_roundtrip(&words_20k, naga::ShaderStage::Compute, "blur_20k_radv");

    for cap16k in [v3d, safari, dawn] {
        let opts = if cap16k.is_webgpu {
            cap16k.wgsl_options([16, 16, 1])
        } else {
            cap16k.spirv_options([16, 16, 1])
        };
        let err = lower_shader(
            &blur_20k,
            "ca_gaussian_blur_cs",
            Some(ShaderStageKind::Compute),
            &opts,
        )
        .unwrap_err();
        assert_eq!(
            err.refusal().map(|r| r.reason),
            Some(RefusalReason::WorkgroupLimitExceeded),
            "[{}] must refuse 20 KiB shared tile with WorkgroupLimitExceeded",
            cap16k.name
        );
    }

    // 6. Workgroup invocation cap (16x32x1 = 512): passes on RADV, refuses on V3D & WebGPU (max 256).
    let blur_4k = build_ca_compute_blur_air(256);
    assert!(lower_shader(
        &blur_4k,
        "ca_gaussian_blur_cs",
        Some(ShaderStageKind::Compute),
        &radv.spirv_options([16, 32, 1]),
    )
    .is_ok());
    for cap256 in [v3d, safari, dawn] {
        let opts = if cap256.is_webgpu {
            cap256.wgsl_options([16, 32, 1])
        } else {
            cap256.spirv_options([16, 32, 1])
        };
        let inv_err = lower_shader(
            &blur_4k,
            "ca_gaussian_blur_cs",
            Some(ShaderStageKind::Compute),
            &opts,
        )
        .unwrap_err();
        assert_eq!(
            inv_err.refusal().map(|r| r.reason),
            Some(RefusalReason::WorkgroupLimitExceeded),
            "[{}] must refuse 512-thread workgroup with WorkgroupLimitExceeded",
            cap256.name
        );
    }

    // 7. Storage buffer per-stage cap (12 active buffers): passes on RADV, refuses on WebGPU Dawn (max 10).
    let bufs_12 = build_many_storage_buffers_compute_air(12);
    let ok_12 = lower_shader(
        &bufs_12,
        "many_buffers_cs",
        Some(ShaderStageKind::Compute),
        &radv.spirv_options([64, 1, 1]),
    )
    .expect("12 buffers must pass on RADV");
    validate_spirv_roundtrip(
        &to_spirv(&ok_12).expect("spv"),
        naga::ShaderStage::Compute,
        "bufs12_radv",
    );

    let dawn_err = lower_shader(
        &bufs_12,
        "many_buffers_cs",
        Some(ShaderStageKind::Compute),
        &dawn.wgsl_options([64, 1, 1]),
    )
    .unwrap_err();
    assert_eq!(
        dawn_err.refusal().map(|r| r.reason),
        Some(RefusalReason::StorageBufferLimitExceeded)
    );

    // 8. 64-bit atomics (add, cmpxchg.weak, AtomicLoad, AtomicStore, AtomicRmw):
    //    refuse cleanly with MissingInt64 on both air2-naga and air2-lower (!has_int64).
    let i64_add = build_i64_atomic_compute_air();
    let i64_cas = build_atomic_cmpxchg_compute_air(64);
    let i64_ld = build_i64_llvm_atomic_inst_air("load");
    let i64_st = build_i64_llvm_atomic_inst_air("store");
    let i64_rmw = build_i64_llvm_atomic_inst_air("rmw");

    let lir_no_i64 = AirLowerOptions::from_caps(&v3d.caps, PointerModel::Physical64);
    for (air, name) in [
        (&i64_add, "atomic_i64_cs"),
        (&i64_cas, "atomic_cmpxchg_i64_cs"),
        (&i64_ld, "llvm_atomic_load_i64_cs"),
        (&i64_st, "llvm_atomic_store_i64_cs"),
        (&i64_rmw, "llvm_atomic_rmw_i64_cs"),
    ] {
        let naga_err = lower_shader(
            air,
            name,
            Some(ShaderStageKind::Compute),
            &v3d.spirv_options([64, 1, 1]),
        )
        .unwrap_err();
        assert_eq!(
            naga_err.refusal().map(|r| r.reason),
            Some(RefusalReason::MissingInt64),
            "air2-naga must refuse {name} with MissingInt64"
        );
        let lir_err = lower_air_to_lir(air, name, Some(ShaderStageKind::Compute), &lir_no_i64)
            .unwrap_err();
        assert_eq!(
            lir_err.refusal().map(|r| r.reason),
            Some(RefusalReason::MissingInt64),
            "air2-lower must refuse {name} with MissingInt64 when !has_int64"
        );
    }

    // 9. Explicit 32-bit cmpxchg: passes on Chrome Dawn WGSL, refuses fail-closed with
    //    DriverQuirkBlocked on Safari WebKit (AVOID_ATOMIC_CMPXCHG_WEAK).
    let i32_cas = build_atomic_cmpxchg_compute_air(32);
    let dawn_cas = lower_shader(
        &i32_cas,
        "atomic_cmpxchg_i32_cs",
        Some(ShaderStageKind::Compute),
        &dawn.wgsl_options([64, 1, 1]),
    )
    .expect("Dawn must compile 32-bit atomicCompareExchangeWeak");
    let dawn_cas_wgsl = to_wgsl(&dawn_cas).expect("dawn cas wgsl");
    assert!(dawn_cas_wgsl.contains("atomicCompareExchangeWeak"));
    validate_wgsl_source(
        &dawn_cas_wgsl,
        naga::valid::Capabilities::empty(),
        "cas_i32_dawn",
    );

    let safari_cas_err = lower_shader(
        &i32_cas,
        "atomic_cmpxchg_i32_cs",
        Some(ShaderStageKind::Compute),
        &safari.wgsl_options([64, 1, 1]),
    )
    .unwrap_err();
    assert_eq!(
        safari_cas_err.refusal().map(|r| r.reason),
        Some(RefusalReason::DriverQuirkBlocked),
        "Safari WebKit must refuse atomicCompareExchangeWeak with DriverQuirkBlocked"
    );

    // 10. Quirk invariants: Mali emits zero OpLogicalNotEqual (165); Safari emits zero
    //     atomicCompareExchangeWeak for sub-word i8 stores.
    let sentinel = build_quirk_sentinel_compute_air();
    let mali_low = lower_shader(
        &sentinel,
        "quirk_sentinel_cs",
        Some(ShaderStageKind::Compute),
        &mali_g720.spirv_options([64, 1, 1]),
    )
    .expect("mali sentinel");
    let mali_spv = to_spirv(&mali_low).expect("mali spv");
    assert!(
        !spv_has_opcode(&mali_spv, 165),
        "Mali SPIR-V must emit zero OpLogicalNotEqual instructions"
    );
    validate_spirv_roundtrip(&mali_spv, naga::ShaderStage::Compute, "sentinel_mali");

    let safari_low = lower_shader(
        &sentinel,
        "quirk_sentinel_cs",
        Some(ShaderStageKind::Compute),
        &safari.wgsl_options([64, 1, 1]),
    )
    .expect("safari sentinel");
    let safari_wgsl = to_wgsl(&safari_low).expect("safari wgsl");
    assert!(
        !safari_wgsl.contains("atomicCompareExchangeWeak"),
        "Safari WebKit WGSL must emit zero atomicCompareExchangeWeak calls:\n{safari_wgsl}"
    );
    validate_wgsl_source(
        &safari_wgsl,
        naga::valid::Capabilities::empty(),
        "sentinel_safari",
    );
}
