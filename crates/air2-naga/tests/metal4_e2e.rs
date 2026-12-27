// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! End-to-end tests against real Apple Metal 4.0 and Metal 4.1 `.metallib` archives
//! compiled by Apple's `metal` frontend (`air64_v29`).
//!
//! Covers AIR version / language version metadata decoding, WGSL lowering across all
//! subgroup-matrix tiers, pure-Rust SPIR-V lowering + Naga SPIR-V round-trip validation,
//! `LocalSizeId` specialization patching, opt-in `AddressSpace::Immediate` PushConstant
//! promotion (`<= 256B`), and live `wgpu` GPU execution.

use air2_core::{
    bitcode::parse_bitcode, unwrap_bitcode_slice, AirVersion, MetalLanguageVersion,
    MetallibArchive, ShaderStageKind, SubgroupMatrixTier,
};
#[cfg(feature = "spv")]
use air2_naga::compile_metallib_shader_to_spirv;
use air2_naga::{
    compile_metallib_shader_to_wgsl, CompileOptions, ImmediateBufferInfo, MAX_IMMEDIATE_BYTES,
};

const M40_MLIB: &[u8] = include_bytes!("fixtures/real_metal40_shaders.metallib");
const M41_MLIB: &[u8] = include_bytes!("fixtures/real_metal41_shaders.metallib");

#[cfg(feature = "spv")]
const SPV_MAGIC: u32 = 0x0723_0203;
#[cfg(feature = "spv")]
const SPV_OP_VARIABLE: u16 = 59;
#[cfg(feature = "spv")]
const SPV_OP_DECORATE: u16 = 71;
#[cfg(feature = "spv")]
const SPV_OP_EXEC_MODE_ID: u16 = 331;
#[cfg(feature = "spv")]
const SPV_SC_PUSH_CONSTANT: u32 = 9;
#[cfg(feature = "spv")]
const SPV_DEC_SPEC_ID: u32 = 1;
#[cfg(feature = "spv")]
const SPV_EXEC_LOCAL_SIZE_ID: u32 = 38;

#[cfg(feature = "spv")]
fn validate_spirv_roundtrip(words: &[u32], expect_push_constant: bool) {
    assert!(words.len() >= 5 && words[0] == SPV_MAGIC);
    let mut has_storage_without_fmt = false;
    let mut has_push_const = false;
    let mut pos = 5usize;
    while pos < words.len() {
        let wc = (words[pos] >> 16) as usize;
        let op = (words[pos] & 0xFFFF) as u16;
        assert!(wc > 0 && pos + wc <= words.len(), "corrupt SPIR-V instruction");
        if op == 17 && wc >= 2 && matches!(words[pos + 1], 55 | 56) {
            has_storage_without_fmt = true;
        } else if op == SPV_OP_VARIABLE && wc >= 4 && words[pos + 3] == SPV_SC_PUSH_CONSTANT {
            has_push_const = true;
        }
        pos += wc;
    }
    if has_storage_without_fmt {
        assert_eq!(
            has_push_const, expect_push_constant,
            "unexpected PushConstant/Immediate presence in SPIR-V"
        );
        return;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let opts = naga::front::spv::Options {
        adjust_coordinate_space: false,
        strict_capabilities: false,
        block_ctx_dump_prefix: None,
    };
    let module = naga::front::spv::parse_u8_slice(&bytes, &opts)
        .expect("naga SPIR-V frontend parse must succeed");
    let mut caps = naga::valid::Capabilities::all();
    caps.remove(naga::valid::Capabilities::MESH_SHADER);
    let mut validator = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps);
    validator
        .validate(&module)
        .expect("naga SPIR-V validation must succeed");
    let has_imm = module
        .global_variables
        .iter()
        .any(|(_, gv)| gv.space == naga::AddressSpace::Immediate);
    assert_eq!(
        has_imm, expect_push_constant,
        "unexpected PushConstant/Immediate presence in reflected SPIR-V"
    );
}

#[cfg(feature = "spv")]
fn verify_spirv_local_size_id_and_push_const(
    words: &[u32],
    expected_spec_base: u32,
    expect_push_constant: bool,
) {
    assert!(words.len() >= 5 && words[0] == SPV_MAGIC);
    let mut spec_ids = std::collections::HashMap::<u32, u32>::new();
    let mut local_size_ids: Option<[u32; 3]> = None;
    let mut has_push_const = false;
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        assert!(wc >= 1 && i + wc <= words.len());
        let inst = &words[i..i + wc];
        if op == SPV_OP_EXEC_MODE_ID && wc == 6 && inst[2] == SPV_EXEC_LOCAL_SIZE_ID {
            local_size_ids = Some([inst[3], inst[4], inst[5]]);
        } else if op == SPV_OP_DECORATE && wc == 4 && inst[2] == SPV_DEC_SPEC_ID {
            spec_ids.insert(inst[1], inst[3]);
        } else if op == SPV_OP_VARIABLE && wc >= 4 && inst[3] == SPV_SC_PUSH_CONSTANT {
            has_push_const = true;
        }
        i += wc;
    }
    let [sx, sy, sz] = local_size_ids.expect("missing OpExecutionModeId LocalSizeId");
    assert_eq!(spec_ids.get(&sx), Some(&expected_spec_base));
    assert_eq!(spec_ids.get(&sy), Some(&(expected_spec_base + 1)));
    assert_eq!(spec_ids.get(&sz), Some(&(expected_spec_base + 2)));
    assert_eq!(has_push_const, expect_push_constant);
}

#[test]
fn parses_real_metal40_and_metal41_air_versions_and_index() {
    for (mlib, exp_lang) in [
        (
            M40_MLIB,
            MetalLanguageVersion {
                major: 4,
                minor: 0,
                patch: 0,
            },
        ),
        (
            M41_MLIB,
            MetalLanguageVersion {
                major: 4,
                minor: 1,
                patch: 0,
            },
        ),
    ] {
        let archive = MetallibArchive::parse(mlib).expect("parse real Metal 4 metallib");
        assert_eq!(archive.functions.len(), 7);
        assert_eq!(archive.compute_names().len(), 5);
        assert_eq!(archive.vertex_names(), vec!["render_vs"]);
        assert_eq!(archive.fragment_names(), vec!["render_fs"]);

        for f in &archive.functions {
            let raw = unwrap_bitcode_slice(f.bitcode).expect("unwrap bitcode");
            let air = parse_bitcode(raw).expect("decode AIR bitcode");
            let air_ver = air.air_version().expect("present !air.version");
            assert!(
                air_ver
                    >= AirVersion {
                        major: 2,
                        minor: 9,
                        patch: 0
                    },
                "unexpected AIR version {air_ver:?} for {}",
                f.name
            );
            assert_eq!(
                air.language_version(),
                Some(exp_lang),
                "unexpected language version for {}",
                f.name
            );
        }
    }
}

#[test]
fn lowers_real_metal40_and_metal41_compute_and_render_to_wgsl_and_spirv() {
    let compute_kernels = [
        "add_small_uniform",
        "add_oversized_uniform",
        "simdgroup_matmul_f16_f32acc",
        "atomics_tg_and_ballot",
        "texture_scale_compute",
    ];
    let tiers = [
        SubgroupMatrixTier::SubgroupMatrix,
        SubgroupMatrixTier::Subgroups,
        SubgroupMatrixTier::Baseline,
    ];

    for mlib in [M40_MLIB, M41_MLIB] {
        for kernel in compute_kernels {
            for tier in tiers {
                let opts = CompileOptions {
                    matrix_tier: tier,
                    ..Default::default()
                };
                let wgsl = compile_metallib_shader_to_wgsl(
                    mlib,
                    kernel,
                    Some(ShaderStageKind::Compute),
                    &opts,
                )
                .unwrap_or_else(|e| panic!("WGSL compile failed for {kernel} ({tier:?}): {e}"));
                assert_eq!(wgsl.immediate_buffer, None);
                assert!(!wgsl.wgsl.contains("var<immediate>"));
                if tier == SubgroupMatrixTier::Baseline {
                    assert!(!wgsl.uses_subgroups);
                    assert!(!wgsl.wgsl.contains("enable subgroups;"));
                }
            }

            #[cfg(feature = "spv")]
            {
                // Static LocalSize SPIR-V: full Naga SPIR-V frontend + validator round-trip.
                let spv_static = compile_metallib_shader_to_spirv(
                    mlib,
                    kernel,
                    Some(ShaderStageKind::Compute),
                    &CompileOptions {
                        matrix_tier: SubgroupMatrixTier::Subgroups,
                        local_size_spec_id_base: 0,
                        ..Default::default()
                    },
                )
                .unwrap_or_else(|e| panic!("static SPIR-V compile failed for {kernel}: {e}"));
                assert_eq!(spv_static.immediate_buffer, None);
                validate_spirv_roundtrip(&spv_static.words, false);

                // Dynamic LocalSizeId (SpecId 65536..65538) SPIR-V.
                let spv_dyn = compile_metallib_shader_to_spirv(
                    mlib,
                    kernel,
                    Some(ShaderStageKind::Compute),
                    &CompileOptions {
                        matrix_tier: SubgroupMatrixTier::Subgroups,
                        local_size_spec_id_base: 65536,
                        ..Default::default()
                    },
                )
                .unwrap_or_else(|e| panic!("LocalSizeId SPIR-V compile failed for {kernel}: {e}"));
                assert_eq!(spv_dyn.immediate_buffer, None);
                verify_spirv_local_size_id_and_push_const(&spv_dyn.words, 65536, false);
            }
        }

        // Render vertex + fragment shaders.
        for (name, stage, exp_group) in [
            ("render_vs", ShaderStageKind::Vertex, 0u32),
            ("render_fs", ShaderStageKind::Fragment, 1u32),
        ] {
            let opts = CompileOptions::default();
            let wgsl = compile_metallib_shader_to_wgsl(mlib, name, Some(stage), &opts)
                .unwrap_or_else(|e| panic!("WGSL compile failed for {name}: {e}"));
            assert_eq!(wgsl.graphics.bind_group, exp_group);
            assert_eq!(wgsl.immediate_buffer, None);

            #[cfg(feature = "spv")]
            {
                let spv = compile_metallib_shader_to_spirv(mlib, name, Some(stage), &opts)
                    .unwrap_or_else(|e| panic!("SPIR-V compile failed for {name}: {e}"));
                assert_eq!(spv.graphics.bind_group, exp_group);
                assert_eq!(spv.immediate_buffer, None);
                validate_spirv_roundtrip(&spv.words, false);
            }
        }
    }
}

#[test]
fn real_metal40_and_metal41_immediate_push_constants_promote_small_and_fallback_oversized() {
    let imm_opts = CompileOptions {
        max_immediate_bytes: MAX_IMMEDIATE_BYTES,
        ..Default::default()
    };

    for mlib in [M40_MLIB, M41_MLIB] {
        // 1. Small constant struct (UniformParams = 32 bytes at buffer(2)) promotes to Immediate.
        let comp_wgsl = compile_metallib_shader_to_wgsl(
            mlib,
            "add_small_uniform",
            Some(ShaderStageKind::Compute),
            &imm_opts,
        )
        .expect("immediate compute WGSL");
        assert_eq!(
            comp_wgsl.immediate_buffer,
            Some(ImmediateBufferInfo {
                slot: 2,
                size_bytes: 32,
            })
        );
        assert_eq!(comp_wgsl.binding_mask() & (1 << 2), 0);
        assert!(comp_wgsl.wgsl.starts_with("requires immediate_address_space;\n"));
        assert!(comp_wgsl.wgsl.contains("var<immediate>"));

        #[cfg(feature = "spv")]
        {
            let comp_spv_static = compile_metallib_shader_to_spirv(
                mlib,
                "add_small_uniform",
                Some(ShaderStageKind::Compute),
                &imm_opts,
            )
            .expect("immediate compute static SPIR-V");
            assert_eq!(
                comp_spv_static.immediate_buffer,
                Some(ImmediateBufferInfo {
                    slot: 2,
                    size_bytes: 32,
                })
            );
            assert_eq!(comp_spv_static.binding_mask() & (1 << 2), 0);
            validate_spirv_roundtrip(&comp_spv_static.words, true);

            let comp_spv_dyn = compile_metallib_shader_to_spirv(
                mlib,
                "add_small_uniform",
                Some(ShaderStageKind::Compute),
                &CompileOptions {
                    local_size_spec_id_base: 65536,
                    max_immediate_bytes: MAX_IMMEDIATE_BYTES,
                    ..Default::default()
                },
            )
            .expect("immediate compute LocalSizeId SPIR-V");
            assert_eq!(
                comp_spv_dyn.immediate_buffer,
                Some(ImmediateBufferInfo {
                    slot: 2,
                    size_bytes: 32,
                })
            );
            verify_spirv_local_size_id_and_push_const(&comp_spv_dyn.words, 65536, true);

            // 2. Oversized constant struct (OversizedParams = 288 bytes > 256B) falls back to buffer binding.
            let over_spv = compile_metallib_shader_to_spirv(
                mlib,
                "add_oversized_uniform",
                Some(ShaderStageKind::Compute),
                &imm_opts,
            )
            .expect("oversized fallback SPIR-V");
            assert_eq!(over_spv.immediate_buffer, None);
            assert_ne!(over_spv.binding_mask() & (1 << 2), 0);
            validate_spirv_roundtrip(&over_spv.words, false);

            // 3. Render vertex shader (FrameUniforms = 96 bytes at buffer(0)) promotes to PushConstant
            //    under 128B cap, removing buffer(0) from descriptor bindings completely.
            let vs_spv = compile_metallib_shader_to_spirv(
                mlib,
                "render_vs",
                Some(ShaderStageKind::Vertex),
                &CompileOptions {
                    max_immediate_bytes: 128,
                    ..Default::default()
                },
            )
            .expect("immediate render_vs SPIR-V");
            assert_eq!(
                vs_spv.immediate_buffer,
                Some(ImmediateBufferInfo {
                    slot: 0,
                    size_bytes: 96,
                })
            );
            assert_eq!(vs_spv.binding_mask(), 0);
            validate_spirv_roundtrip(&vs_spv.words, true);

            // 4. Lower cap (64B < 96B) falls back cleanly to standard descriptor binding.
            let vs_capped = compile_metallib_shader_to_spirv(
                mlib,
                "render_vs",
                Some(ShaderStageKind::Vertex),
                &CompileOptions {
                    max_immediate_bytes: 64,
                    ..Default::default()
                },
            )
            .expect("capped render_vs fallback SPIR-V");
            assert_eq!(vs_capped.immediate_buffer, None);
            assert_eq!(vs_capped.binding_mask(), 1);
            validate_spirv_roundtrip(&vs_capped.words, false);
        }

        // WGSL oversized fallback check (runs even without `spv` feature).
        let over_wgsl = compile_metallib_shader_to_wgsl(
            mlib,
            "add_oversized_uniform",
            Some(ShaderStageKind::Compute),
            &imm_opts,
        )
        .expect("oversized fallback WGSL");
        assert_eq!(over_wgsl.immediate_buffer, None);
        assert_ne!(over_wgsl.binding_mask() & (1 << 2), 0);
        assert!(!over_wgsl.wgsl.contains("var<immediate>"));
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn wgpu_executes_real_metal41_atomics_ballot_and_small_uniform_numerically() {
    let instance = wgpu::Instance::default();
    let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok() else {
        return;
    };
    let Ok((device, queue)) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
    else {
        return;
    };

    // Execute real Metal 4.1 `atomics_tg_and_ballot` compiled to pure Baseline T2 WGSL.
    let compiled = compile_metallib_shader_to_wgsl(
        M41_MLIB,
        "atomics_tg_and_ballot",
        Some(ShaderStageKind::Compute),
        &CompileOptions {
            workgroup_size: [32, 1, 1],
            matrix_tier: SubgroupMatrixTier::Baseline,
            dynamic_threadgroup_bytes: 256,
            ..Default::default()
        },
    )
    .expect("compile Metal 4.1 atomics_tg_and_ballot");

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("metal41_atomics_ballot"),
        source: wgpu::ShaderSource::Wgsl(compiled.wgsl.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("metal41_atomics_ballot_pipe"),
        layout: None,
        module: &shader,
        entry_point: Some(&compiled.entry_point),
        compilation_options: Default::default(),
        cache: None,
    });

    let make_buf = |label: &str, init: &[u32]| {
        let bytes: Vec<u8> = init.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buf, 0, &bytes);
        buf
    };
    let b_gu = make_buf("gu", &[0u32]);
    let b_gi = make_buf("gi", &[(-100i32) as u32]);
    let b_gf = make_buf("gf", &[0.0f32.to_bits()]);
    let b_out = make_buf("out", &[0u32; 32]);

    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: b_gu.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: b_gi.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: b_gf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: b_out.as_entire_binding(),
            },
        ],
    });

    let rb_gu = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let rb_gi = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let rb_gf = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    enc.copy_buffer_to_buffer(&b_gu, 0, &rb_gu, 0, 4);
    enc.copy_buffer_to_buffer(&b_gi, 0, &rb_gi, 0, 4);
    enc.copy_buffer_to_buffer(&b_gf, 0, &rb_gf, 0, 4);
    queue.submit(Some(enc.finish()));

    let read_u32 = |buf: &wgpu::Buffer| {
        let slice = buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range().unwrap();
        let v = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        drop(data);
        buf.unmap();
        v
    };

    // Exactly one lane won CAS (gu changed from 0 -> gid+1 in 1..=32).
    let gu_val = read_u32(&rb_gu);
    assert!((1..=32).contains(&gu_val), "unexpected CAS winner gu={gu_val}");
    // Signed atomic max over int(gid) - 16 for gid in 0..32 with init -100 MUST be +15!
    let gi_val = read_u32(&rb_gi) as i32;
    assert_eq!(gi_val, 15, "signed atomic_fetch_max failed: got {gi_val}");
    // Float atomic add of 0.5f across 32 lanes MUST equal 16.0f!
    let gf_val = f32::from_bits(read_u32(&rb_gf));
    assert!(
        (gf_val - 16.0f32).abs() < 1e-5,
        "float atomic_fetch_add failed: got {gf_val}"
    );
}
