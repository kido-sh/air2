// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! End-to-end graphics shader compilation, SPIR-V round-trip validation, and real
//! `wgpu` 31 GPU render/compute execution tests for Apple AIR vertex, fragment,
//! and texture/sampler shaders.

use std::path::Path;

use air2_naga::{
    compile_metallib_shader_to_spirv, compile_metallib_shader_to_wgsl, CompileOptions,
    InterpolationMode, MetallibArchive, ShaderStageKind, SAMPLER_BINDING_BASE,
    TEXTURE_BINDING_BASE,
};

const GRAPHICS_METALLIB: &[u8] = include_bytes!("fixtures/real_graphics_shaders.metallib");

fn roundtrip_validate_spirv(
    words: &[u32],
    expected_stage: naga::ShaderStage,
    expected_entry: &str,
) -> naga::Module {
    assert!(words.len() > 16, "SPIR-V binary too small");
    assert_eq!(words[0], 0x0723_0203, "invalid SPIR-V magic word");
    assert!(
        words[1] >= 0x0001_0500,
        "expected SPIR-V >= 1.5 for Vulkan 1.3, got 0x{:08x}",
        words[1]
    );

    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }

    let spv_in_opts = naga::front::spv::Options {
        adjust_coordinate_space: false,
        strict_capabilities: false,
        block_ctx_dump_prefix: None,
    };
    let parsed = naga::front::spv::parse_u8_slice(&bytes, &spv_in_opts)
        .unwrap_or_else(|e| panic!("naga::front::spv failed to parse '{expected_entry}': {e}"));

    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&parsed)
        .unwrap_or_else(|e| panic!("SPIR-V round-trip validation failed for '{expected_entry}': {}", e.emit_to_string("")));

    let ep = parsed
        .entry_points
        .iter()
        .find(|e| e.name == expected_entry)
        .unwrap_or_else(|| {
            panic!(
                "round-tripped SPIR-V missing entry point '{expected_entry}' (got {:?})",
                parsed
                    .entry_points
                    .iter()
                    .map(|e| (&e.name, e.stage))
                    .collect::<Vec<_>>()
            )
        });
    assert_eq!(ep.stage, expected_stage, "SPIR-V entry stage mismatch");
    parsed
}

#[test]
fn all_six_graphics_fixture_shaders_compile_wgsl_and_spirv_roundtrip() {
    let archive = MetallibArchive::parse(GRAPHICS_METALLIB).expect("parse graphics metallib");
    assert_eq!(archive.functions.len(), 6);
    assert_eq!(archive.vertex_names(), vec!["cube_vertex", "quad_vertex"]);
    assert_eq!(
        archive.fragment_names(),
        vec!["cube_fragment", "textured_quad_fragment", "mrt_fragment"]
    );
    assert_eq!(archive.compute_names(), vec!["texture_invert_compute"]);

    let opts = CompileOptions::default();

    // 1. cube_vertex
    let vs_w = compile_metallib_shader_to_wgsl(
        GRAPHICS_METALLIB,
        "cube_vertex",
        Some(ShaderStageKind::Vertex),
        &opts,
    )
    .expect("cube_vertex WGSL");
    assert_eq!(vs_w.stage, ShaderStageKind::Vertex);
    assert_eq!(vs_w.graphics.bind_group, 0);
    assert_eq!(vs_w.binding_mask(), 0x1);
    assert_eq!(vs_w.readonly_mask(), 0x1);
    assert_eq!(vs_w.graphics.vertex_input_mask(), 0x7); // attributes 0, 1, 2
    assert_eq!(vs_w.graphics.varyings.len(), 2);
    assert_eq!(vs_w.graphics.varyings[0].location, 0);
    assert_eq!(vs_w.graphics.varyings[1].location, 1);
    assert_eq!(
        vs_w.graphics.varyings[1].interpolation,
        InterpolationMode::Flat
    );
    assert!(vs_w.wgsl.contains("@vertex"));
    assert!(vs_w.wgsl.contains("@group(0) @binding(0)"));
    assert!(vs_w.wgsl.contains("@interpolate(flat)"));

    let vs_s = compile_metallib_shader_to_spirv(
        GRAPHICS_METALLIB,
        "cube_vertex",
        Some(ShaderStageKind::Vertex),
        &opts,
    )
    .expect("cube_vertex SPIR-V");
    let vs_rt = roundtrip_validate_spirv(&vs_s.words, naga::ShaderStage::Vertex, "cube_vertex");
    // Verify descriptor set 0, binding 0 on vertex uniform buffer.
    assert!(vs_rt.global_variables.iter().any(|(_, gv)| {
        gv.binding
            == Some(naga::ResourceBinding {
                group: 0,
                binding: 0,
            })
    }));

    // 2. cube_fragment
    let fs_w = compile_metallib_shader_to_wgsl(
        GRAPHICS_METALLIB,
        "cube_fragment",
        Some(ShaderStageKind::Fragment),
        &opts,
    )
    .expect("cube_fragment WGSL");
    assert_eq!(fs_w.stage, ShaderStageKind::Fragment);
    assert_eq!(fs_w.graphics.bind_group, 1);
    assert_eq!(fs_w.binding_mask(), 0x1);
    assert_eq!(fs_w.graphics.color_output_mask(), 0x1);
    assert!(fs_w.wgsl.contains("@fragment"));
    assert!(fs_w.wgsl.contains("@group(1) @binding(0)"));
    assert!(fs_w.wgsl.contains("@builtin(front_facing)"));

    let fs_s = compile_metallib_shader_to_spirv(
        GRAPHICS_METALLIB,
        "cube_fragment",
        Some(ShaderStageKind::Fragment),
        &opts,
    )
    .expect("cube_fragment SPIR-V");
    let fs_rt = roundtrip_validate_spirv(&fs_s.words, naga::ShaderStage::Fragment, "cube_fragment");
    assert!(fs_rt.global_variables.iter().any(|(_, gv)| {
        gv.binding
            == Some(naga::ResourceBinding {
                group: 1,
                binding: 0,
            })
    }));

    // 3. quad_vertex + textured_quad_fragment
    let qv_s = compile_metallib_shader_to_spirv(
        GRAPHICS_METALLIB,
        "quad_vertex",
        Some(ShaderStageKind::Vertex),
        &opts,
    )
    .expect("quad_vertex SPIR-V");
    roundtrip_validate_spirv(&qv_s.words, naga::ShaderStage::Vertex, "quad_vertex");

    let qf_w = compile_metallib_shader_to_wgsl(
        GRAPHICS_METALLIB,
        "textured_quad_fragment",
        Some(ShaderStageKind::Fragment),
        &opts,
    )
    .expect("textured_quad_fragment WGSL");
    assert_eq!(qf_w.graphics.bind_group, 1);
    assert_eq!(qf_w.texture_mask(), 0x1);
    assert_eq!(qf_w.sampler_mask(), 0x1);
    assert_eq!(qf_w.graphics.textures[0].binding, TEXTURE_BINDING_BASE);
    assert_eq!(qf_w.graphics.samplers[0].binding, SAMPLER_BINDING_BASE);
    assert!(qf_w.wgsl.contains("@group(1) @binding(32)"));
    assert!(qf_w.wgsl.contains("@group(1) @binding(48)"));
    assert!(qf_w.wgsl.contains("textureSample("));
    assert!(qf_w.wgsl.contains("dpdx("));
    assert!(qf_w.wgsl.contains("dpdy("));
    assert!(qf_w.wgsl.contains("discard;"));

    let qf_s = compile_metallib_shader_to_spirv(
        GRAPHICS_METALLIB,
        "textured_quad_fragment",
        Some(ShaderStageKind::Fragment),
        &opts,
    )
    .expect("textured_quad_fragment SPIR-V");
    let qf_rt = roundtrip_validate_spirv(
        &qf_s.words,
        naga::ShaderStage::Fragment,
        "textured_quad_fragment",
    );
    assert!(qf_rt.global_variables.iter().any(|(_, gv)| {
        gv.binding
            == Some(naga::ResourceBinding {
                group: 1,
                binding: 32,
            })
    }));
    assert!(qf_rt.global_variables.iter().any(|(_, gv)| {
        gv.binding
            == Some(naga::ResourceBinding {
                group: 1,
                binding: 48,
            })
    }));

    // 4. mrt_fragment
    let mrt_w = compile_metallib_shader_to_wgsl(
        GRAPHICS_METALLIB,
        "mrt_fragment",
        Some(ShaderStageKind::Fragment),
        &opts,
    )
    .expect("mrt_fragment WGSL");
    assert_eq!(mrt_w.graphics.color_output_mask(), 0x3); // color(0) and color(1)
    assert!(mrt_w.graphics.writes_depth);
    assert!(mrt_w.wgsl.contains("@location(0)"));
    assert!(mrt_w.wgsl.contains("@location(1)"));
    assert!(mrt_w.wgsl.contains("@builtin(frag_depth)"));

    let mrt_s = compile_metallib_shader_to_spirv(
        GRAPHICS_METALLIB,
        "mrt_fragment",
        Some(ShaderStageKind::Fragment),
        &opts,
    )
    .expect("mrt_fragment SPIR-V");
    roundtrip_validate_spirv(&mrt_s.words, naga::ShaderStage::Fragment, "mrt_fragment");

    // 5. texture_invert_compute
    let cs_w = compile_metallib_shader_to_wgsl(
        GRAPHICS_METALLIB,
        "texture_invert_compute",
        Some(ShaderStageKind::Compute),
        &CompileOptions {
            workgroup_size: [8, 8, 1],
            ..Default::default()
        },
    )
    .expect("texture_invert_compute WGSL");
    assert_eq!(cs_w.stage, ShaderStageKind::Compute);
    assert_eq!(cs_w.graphics.bind_group, 0);
    assert_eq!(cs_w.texture_mask(), 0x3);
    assert!(cs_w.wgsl.contains("@group(0) @binding(32)"));
    assert!(cs_w.wgsl.contains("@group(0) @binding(33)"));

    let cs_s = compile_metallib_shader_to_spirv(
        GRAPHICS_METALLIB,
        "texture_invert_compute",
        Some(ShaderStageKind::Compute),
        &CompileOptions {
            workgroup_size: [8, 8, 1],
            ..Default::default()
        },
    )
    .expect("texture_invert_compute SPIR-V");
    assert!(cs_s.words.len() > 16);
    assert_eq!(cs_s.words[0], 0x0723_0203);
    assert!(cs_s.words[1] >= 0x0001_0500);
    // Verify storage image uses ImageFormat::Unknown (0) with StorageImageWriteWithoutFormat (56).
    let mut has_write_without_fmt = false;
    let mut found_storage_img = false;
    let mut pos = 5usize;
    while pos < cs_s.words.len() {
        let wc = (cs_s.words[pos] >> 16) as usize;
        let op = (cs_s.words[pos] & 0xFFFF) as u16;
        assert!(wc > 0 && pos + wc <= cs_s.words.len());
        if op == 17 && wc >= 2 && cs_s.words[pos + 1] == 56 {
            has_write_without_fmt = true;
        } else if op == 25 && wc >= 9 && cs_s.words[pos + 7] == 2 && cs_s.words[pos + 3] != 6 {
            found_storage_img = true;
            assert_eq!(
                cs_s.words[pos + 8],
                0,
                "storage OpTypeImage must use ImageFormat::Unknown (0)"
            );
        }
        pos += wc;
    }
    assert!(found_storage_img, "expected storage image in texture_invert_compute");
    assert!(
        has_write_without_fmt,
        "expected Capability StorageImageWriteWithoutFormat (56) in texture_invert_compute"
    );
}

#[test]
fn real_apple_system_graphics_metallibs_wgsl_and_spirv_roundtrip() {
    let candidates = [
        "/System/Library/Frameworks/SpriteKit.framework/Versions/A/Resources/default.metallib",
        "/System/Library/Frameworks/CoreDisplay.framework/Versions/A/Resources/default.metallib",
    ];
    let opts = CompileOptions::default();

    for path_str in candidates {
        let p = Path::new(path_str);
        if !p.exists() {
            continue;
        }
        let data = std::fs::read(p).expect("read system metallib");
        let archive = MetallibArchive::parse(&data).expect("parse system metallib");
        assert!(!archive.functions.is_empty());

        for mf in &archive.functions {
            let stage = ShaderStageKind::from_fn_type(mf.fn_type).expect("known stage");
            let wgsl = compile_metallib_shader_to_wgsl(&data, mf.name, Some(stage), &opts)
                .unwrap_or_else(|e| panic!("WGSL failed for {path_str}::{}: {e}", mf.name));
            assert!(!wgsl.wgsl.is_empty());

            let spv = compile_metallib_shader_to_spirv(&data, mf.name, Some(stage), &opts)
                .unwrap_or_else(|e| panic!("SPIR-V failed for {path_str}::{}: {e}", mf.name));
            let naga_stage = match stage {
                ShaderStageKind::Vertex => naga::ShaderStage::Vertex,
                ShaderStageKind::Fragment => naga::ShaderStage::Fragment,
                ShaderStageKind::Compute => naga::ShaderStage::Compute,
            };
            roundtrip_validate_spirv(&spv.words, naga_stage, &spv.entry_point);
        }
    }
}

#[test]
fn quartzcore_glass_sdf_shaders_emit_outlined_helpers_and_validate() {
    let p = Path::new(
        "/System/Library/Frameworks/QuartzCore.framework/Versions/A/Resources/default.metallib",
    );
    if !p.exists() {
        return;
    }
    let data = std::fs::read(p).expect("read QuartzCore default.metallib");
    let archive = MetallibArchive::parse(&data).expect("parse QuartzCore default.metallib");
    let opts = CompileOptions::default();

    for name in [
        "glass_background_sdf_minimal_lpf",
        "glass_background_sdf_all_lpf",
        "glass_background_sdf_all_lph",
        "glass_foreground_sdf_lpf",
    ] {
        let Some(mf) = archive.find_function(name) else {
            continue;
        };
        let stage = ShaderStageKind::from_fn_type(mf.fn_type).expect("known stage");
        let wgsl = compile_metallib_shader_to_wgsl(&data, name, Some(stage), &opts)
            .unwrap_or_else(|e| panic!("WGSL failed for QuartzCore::{name}: {e}"));
        assert!(
            wgsl.wgsl.contains("fn air_fn_"),
            "expected outlined Naga helper function in WGSL for QuartzCore::{name}"
        );

        let spv = compile_metallib_shader_to_spirv(&data, name, Some(stage), &opts)
            .unwrap_or_else(|e| panic!("SPIR-V failed for QuartzCore::{name}: {e}"));
        let mut op_fn = 0usize;
        let mut op_call = 0usize;
        let mut pos = 5usize;
        while pos < spv.words.len() {
            let wc = (spv.words[pos] >> 16) as usize;
            let op = (spv.words[pos] & 0xFFFF) as u16;
            if wc == 0 || pos + wc > spv.words.len() {
                break;
            }
            if op == 54 {
                op_fn += 1;
            } else if op == 57 {
                op_call += 1;
            }
            pos += wc;
        }
        assert!(
            op_fn >= 2 && op_call >= 4,
            "expected OpFunction>=2 and OpFunctionCall>=4 for QuartzCore::{name}, got fn={op_fn} call={op_call}"
        );
        roundtrip_validate_spirv(&spv.words, naga::ShaderStage::Fragment, &spv.entry_point);
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod gpu_tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard};
    use wgpu::util::DeviceExt;

    static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

    /// Serialize `wgpu::Instance` creation, execution, and teardown across test
    /// threads (Mesa llvmpipe / Vulkan shader cache is not safe under parallel
    /// multi-instance init/destroy). Field order guarantees `device` and `queue`
    /// drop before `_guard` releases the lock.
    struct GpuTestSession {
        device: wgpu::Device,
        queue: wgpu::Queue,
        _guard: MutexGuard<'static, ()>,
    }

    fn try_create_device() -> Option<GpuTestSession> {
        let guard = GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .or_else(|_| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
                ..Default::default()
            }))
        });
        let adapter = match adapter {
            Ok(a) => a,
            Err(e) => {
                if std::env::var("AIR2_REQUIRE_WEBGPU").as_deref() == Ok("1") {
                    panic!("AIR2_REQUIRE_WEBGPU=1 set but no WebGPU adapter available: {e}");
                }
                eprintln!("[air2-naga] skipping graphics GPU test: no adapter available ({e})");
                return None;
            }
        };
        let info = adapter.get_info();
        eprintln!(
            "[air2-naga] running graphics GPU test on {:?} ({})",
            info.backend, info.name
        );
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("air2-graphics-e2e"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .ok()?;
        Some(GpuTestSession {
            device,
            queue,
            _guard: guard,
        })
    }

    fn readback_rgba8_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let bytes_per_row = (width * 4).next_multiple_of(256);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rgba8-readback"),
            size: u64::from(bytes_per_row * height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(enc.finish()));
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let mapped = slice.get_mapped_range().unwrap();
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            let row = (y * bytes_per_row) as usize;
            pixels.extend_from_slice(&mapped[row..row + (width * 4) as usize]);
        }
        drop(mapped);
        readback.unmap();
        pixels
    }

    fn f32_slice_bytes(xs: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 4);
        for &x in xs {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    #[test]
    fn wgpu_render_colored_triangle_attributes_uniforms_and_flat_varying() {
        let Some(gpu) = try_create_device() else {
            return;
        };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let opts = CompileOptions::default();
        let vs = compile_metallib_shader_to_wgsl(
            GRAPHICS_METALLIB,
            "cube_vertex",
            Some(ShaderStageKind::Vertex),
            &opts,
        )
        .expect("compile cube_vertex");
        let fs = compile_metallib_shader_to_wgsl(
            GRAPHICS_METALLIB,
            "cube_fragment",
            Some(ShaderStageKind::Fragment),
            &opts,
        )
        .expect("compile cube_fragment");

        let vs_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cube_vertex"),
            source: wgpu::ShaderSource::Wgsl(vs.wgsl.into()),
        });
        let fs_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cube_fragment"),
            source: wgpu::ShaderSource::Wgsl(fs.wgsl.into()),
        });

        let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vs-group0"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bgl1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fs-group1"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cube-layout"),
            bind_group_layouts: &[Some(&bgl0), Some(&bgl1)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cube-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &vs_mod,
                entry_point: Some(&vs.entry_point),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 28,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 12,
                            shader_location: 1,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Uint32,
                            offset: 24,
                            shader_location: 2,
                        },
                    ],
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &fs_mod,
                entry_point: Some(&fs.entry_point),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // Full-coverage CCW triangle in clip space, vertex color = (0.8, 0.4, 0.2), face_id = 2.
        // Vertex tint = (0.5, 1.0, 1.0, 1.0) -> (0.4, 0.4, 0.2, 1.0).
        // Fragment scale = (1.0, 0.5, 1.0, 1.0) -> (0.4, 0.2, 0.2, 1.0).
        // flat_id == 2 adds +0.25 to blue -> (0.4, 0.2, 0.45, 1.0) -> ~(102, 51, 115, 255).
        let mut vbytes = Vec::new();
        for &(x, y, z) in &[(-1.0f32, -1.0f32, 0.5f32), (3.0, -1.0, 0.5), (-1.0, 3.0, 0.5)] {
            vbytes.extend_from_slice(&x.to_le_bytes());
            vbytes.extend_from_slice(&y.to_le_bytes());
            vbytes.extend_from_slice(&z.to_le_bytes());
            vbytes.extend_from_slice(&0.8f32.to_le_bytes());
            vbytes.extend_from_slice(&0.4f32.to_le_bytes());
            vbytes.extend_from_slice(&0.2f32.to_le_bytes());
            vbytes.extend_from_slice(&2u32.to_le_bytes());
        }
        let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vbuf"),
            contents: &vbytes,
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ibuf"),
            contents: &[0, 0, 1, 0, 2, 0],
            usage: wgpu::BufferUsages::INDEX,
        });

        // Identity 4x4 matrix + tint (0.5, 1.0, 1.0, 1.0).
        let vs_uniforms = f32_slice_bytes(&[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5,
            1.0, 1.0, 1.0,
        ]);
        let vs_ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vs-uniforms"),
            contents: &vs_uniforms,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let fs_uniforms = f32_slice_bytes(&[1.0, 0.5, 1.0, 1.0]);
        let fs_ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fs-uniforms"),
            contents: &fs_uniforms,
            usage: wgpu::BufferUsages::STORAGE,
        });

        let bg0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg0"),
            layout: &bgl0,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: vs_ubuf.as_entire_binding(),
            }],
        });
        let bg1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg1"),
            layout: &bgl1,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: fs_ubuf.as_entire_binding(),
            }],
        });

        let (w, h) = (32u32, 32u32);
        let rt = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rt"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = rt.create_view(&Default::default());

        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cube-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            rp.set_pipeline(&pipeline);
            rp.set_bind_group(0, &bg0, &[]);
            rp.set_bind_group(1, &bg1, &[]);
            rp.set_vertex_buffer(0, vbuf.slice(..));
            rp.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint16);
            rp.draw_indexed(0..3, 0, 0..1);
        }
        queue.submit(Some(enc.finish()));

        let pixels = readback_rgba8_texture(device, queue, &rt, w, h);
        let center = ((16 * w + 16) * 4) as usize;
        let rgba = &pixels[center..center + 4];
        assert!(
            (rgba[0] as i32 - 102).abs() <= 2
                && (rgba[1] as i32 - 51).abs() <= 2
                && (rgba[2] as i32 - 115).abs() <= 2
                && rgba[3] == 255,
            "unexpected center pixel RGBA: {rgba:?} (expected ~[102, 51, 115, 255])"
        );
    }

    #[test]
    fn wgpu_render_textured_quad_sampler_discard_and_derivatives() {
        let Some(gpu) = try_create_device() else {
            return;
        };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let opts = CompileOptions::default();
        let vs = compile_metallib_shader_to_wgsl(
            GRAPHICS_METALLIB,
            "quad_vertex",
            Some(ShaderStageKind::Vertex),
            &opts,
        )
        .expect("compile quad_vertex");
        let fs = compile_metallib_shader_to_wgsl(
            GRAPHICS_METALLIB,
            "textured_quad_fragment",
            Some(ShaderStageKind::Fragment),
            &opts,
        )
        .expect("compile textured_quad_fragment");

        let vs_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("quad_vertex"),
            source: wgpu::ShaderSource::Wgsl(vs.wgsl.into()),
        });
        let fs_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("textured_quad_fragment"),
            source: wgpu::ShaderSource::Wgsl(fs.wgsl.into()),
        });

        let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quad-g0"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bgl1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quad-g1"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: TEXTURE_BINDING_BASE,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: SAMPLER_BINDING_BASE,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("quad-layout"),
            bind_group_layouts: &[Some(&bgl0), Some(&bgl1)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("quad-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &vs_mod,
                entry_point: Some(&vs.entry_point),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &fs_mod,
                entry_point: Some(&fs.entry_point),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // Two triangles covering [-1, 1] x [-1, 1] with UV (0,0) at top-left, (1,1) at bottom-right.
        // Each QuadVert = { vec4 pos, vec2 uv, vec2 pad } (8 floats).
        let quad_verts = f32_slice_bytes(&[
            -1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, // TL
            -1.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, // BL
            1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, // BR
            -1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, // TL
            1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, // BR
            1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, // TR
        ]);
        let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("quad-verts"),
            contents: &quad_verts,
            usage: wgpu::BufferUsages::STORAGE,
        });

        // 2x2 RGBA texture:
        // (0,0) TL = Red opaque, (1,0) TR = Transparent (triggers discard_fragment!)
        // (0,1) BL = Green opaque, (1,1) BR = Blue opaque
        let tex_data: [u8; 16] = [
            255, 0, 0, 255, // TL: Red
            0, 0, 0, 0, // TR: alpha=0 -> discard!
            0, 255, 0, 255, // BL: Green
            0, 0, 255, 255, // BR: Blue
        ];
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("src-tex"),
            size: wgpu::Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            tex.as_image_copy(),
            &tex_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(2),
            },
            wgpu::Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: 1,
            },
        );
        let tex_view = tex.create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let bg0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quad-bg0"),
            layout: &bgl0,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: vbuf.as_entire_binding(),
            }],
        });
        let bg1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quad-bg1"),
            layout: &bgl1,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: TEXTURE_BINDING_BASE,
                    resource: wgpu::BindingResource::TextureView(&tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: SAMPLER_BINDING_BASE,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        let (w, h) = (32u32, 32u32);
        let rt = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("quad-rt"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = rt.create_view(&Default::default());

        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("quad-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 1.0,
                            g: 0.0,
                            b: 1.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            rp.set_pipeline(&pipeline);
            rp.set_bind_group(0, &bg0, &[]);
            rp.set_bind_group(1, &bg1, &[]);
            rp.draw(0..6, 0..1);
        }
        queue.submit(Some(enc.finish()));

        let pixels = readback_rgba8_texture(device, queue, &rt, w, h);
        let px = |x: u32, y: u32| -> [u8; 4] {
            let i = ((y * w + x) * 4) as usize;
            [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
        };
        assert_eq!(px(8, 8), [255, 0, 0, 255], "TL quadrant must be red");
        assert_eq!(
            px(24, 8),
            [255, 0, 255, 255],
            "TR quadrant must keep magenta clear color after discard_fragment()"
        );
        assert_eq!(px(8, 24), [0, 255, 0, 255], "BL quadrant must be green");
        assert_eq!(px(24, 24), [0, 0, 255, 255], "BR quadrant must be blue");
    }

    #[test]
    fn wgpu_render_mrt_two_color_targets_and_frag_depth() {
        let Some(gpu) = try_create_device() else {
            return;
        };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let opts = CompileOptions::default();
        let vs = compile_metallib_shader_to_wgsl(
            GRAPHICS_METALLIB,
            "cube_vertex",
            Some(ShaderStageKind::Vertex),
            &opts,
        )
        .expect("compile cube_vertex");
        let fs = compile_metallib_shader_to_wgsl(
            GRAPHICS_METALLIB,
            "mrt_fragment",
            Some(ShaderStageKind::Fragment),
            &opts,
        )
        .expect("compile mrt_fragment");

        let vs_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cube_vertex"),
            source: wgpu::ShaderSource::Wgsl(vs.wgsl.into()),
        });
        let fs_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mrt_fragment"),
            source: wgpu::ShaderSource::Wgsl(fs.wgsl.into()),
        });

        let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mrt-g0"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mrt-layout"),
            bind_group_layouts: &[Some(&bgl0)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mrt-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &vs_mod,
                entry_point: Some(&vs.entry_point),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 28,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 12,
                            shader_location: 1,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Uint32,
                            offset: 24,
                            shader_location: 2,
                        },
                    ],
                })],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &fs_mod,
                entry_point: Some(&fs.entry_point),
                compilation_options: Default::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            multiview_mask: None,
            cache: None,
        });

        let mut vbytes = Vec::new();
        for &(x, y, z) in &[(-1.0f32, -1.0f32, 0.2f32), (3.0, -1.0, 0.2), (-1.0, 3.0, 0.2)] {
            vbytes.extend_from_slice(&x.to_le_bytes());
            vbytes.extend_from_slice(&y.to_le_bytes());
            vbytes.extend_from_slice(&z.to_le_bytes());
            vbytes.extend_from_slice(&0.25f32.to_le_bytes());
            vbytes.extend_from_slice(&0.5f32.to_le_bytes());
            vbytes.extend_from_slice(&0.75f32.to_le_bytes());
            vbytes.extend_from_slice(&0u32.to_le_bytes());
        }
        let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mrt-vbuf"),
            contents: &vbytes,
            usage: wgpu::BufferUsages::VERTEX,
        });
        let vs_uniforms = f32_slice_bytes(&[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0,
            1.0, 1.0, 1.0,
        ]);
        let vs_ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mrt-ubuf"),
            contents: &vs_uniforms,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bg0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mrt-bg0"),
            layout: &bgl0,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: vs_ubuf.as_entire_binding(),
            }],
        });

        let (w, h) = (16u32, 16u32);
        let mk_rt = |lbl| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(lbl),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let rt0 = mk_rt("mrt-rt0");
        let rt1 = mk_rt("mrt-rt1");
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mrt-depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });

        let v0 = rt0.create_view(&Default::default());
        let v1 = rt1.create_view(&Default::default());
        let vd = depth.create_view(&Default::default());

        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mrt-pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &v0,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &v1,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &vd,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            rp.set_pipeline(&pipeline);
            rp.set_bind_group(0, &bg0, &[]);
            rp.set_vertex_buffer(0, vbuf.slice(..));
            rp.draw(0..3, 0..1);
        }
        queue.submit(Some(enc.finish()));

        let p0 = readback_rgba8_texture(device, queue, &rt0, w, h);
        let p1 = readback_rgba8_texture(device, queue, &rt1, w, h);
        let c = ((8 * w + 8) * 4) as usize;
        assert!(
            (p0[c] as i32 - 64).abs() <= 2
                && (p0[c + 1] as i32 - 128).abs() <= 2
                && (p0[c + 2] as i32 - 191).abs() <= 2
                && p0[c + 3] == 255,
            "MRT color(0) mismatch: {:?}",
            &p0[c..c + 4]
        );
        assert!(
            (p1[c] as i32 - 191).abs() <= 2
                && (p1[c + 1] as i32 - 128).abs() <= 2
                && (p1[c + 2] as i32 - 64).abs() <= 2
                && p1[c + 3] == 255,
            "MRT color(1) mismatch: {:?}",
            &p1[c..c + 4]
        );
    }

    #[test]
    fn wgpu_compute_texture2d_read_write() {
        let Some(gpu) = try_create_device() else {
            return;
        };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let cs = compile_metallib_shader_to_wgsl(
            GRAPHICS_METALLIB,
            "texture_invert_compute",
            Some(ShaderStageKind::Compute),
            &CompileOptions {
                workgroup_size: [4, 4, 1],
                ..Default::default()
            },
        )
        .expect("compile texture_invert_compute");

        let cs_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("texture_invert_compute"),
            source: wgpu::ShaderSource::Wgsl(cs.wgsl.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tex-rw-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: TEXTURE_BINDING_BASE,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: TEXTURE_BINDING_BASE + 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tex-rw-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tex-rw-pipeline"),
            layout: Some(&layout),
            module: &cs_mod,
            entry_point: Some(&cs.entry_point),
            compilation_options: Default::default(),
            cache: None,
        });

        let (w, h) = (4u32, 4u32);
        let mut src_floats = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                src_floats.push(x as f32 * 0.25);
                src_floats.push(y as f32 * 0.25);
                src_floats.push(0.2);
                src_floats.push(0.9);
            }
        }
        let src_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("src-f32"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            src_tex.as_image_copy(),
            &f32_slice_bytes(&src_floats),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 16),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let dst_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dst-f32"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });

        let src_view = src_tex.create_view(&Default::default());
        let dst_view = dst_tex.create_view(&Default::default());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tex-rw-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: TEXTURE_BINDING_BASE,
                    resource: wgpu::BindingResource::TextureView(&src_view),
                },
                wgpu::BindGroupEntry {
                    binding: TEXTURE_BINDING_BASE + 1,
                    resource: wgpu::BindingResource::TextureView(&dst_view),
                },
            ],
        });

        let bytes_per_row = (w * 16).next_multiple_of(256);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dst-f32-readback"),
            size: u64::from(bytes_per_row * h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&pipeline);
            cp.set_bind_group(0, &bg, &[]);
            cp.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_texture_to_buffer(
            dst_tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(enc.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let mapped = slice.get_mapped_range().unwrap();
        for y in 0..h {
            let row_off = (y * bytes_per_row) as usize;
            for x in 0..w {
                let off = row_off + (x * 16) as usize;
                let r = f32::from_le_bytes(mapped[off..off + 4].try_into().unwrap());
                let g = f32::from_le_bytes(mapped[off + 4..off + 8].try_into().unwrap());
                let b = f32::from_le_bytes(mapped[off + 8..off + 12].try_into().unwrap());
                let a = f32::from_le_bytes(mapped[off + 12..off + 16].try_into().unwrap());
                let er = 1.0 - (x as f32 * 0.25);
                let eg = 1.0 - (y as f32 * 0.25);
                assert!(
                    (r - er).abs() < 1e-5
                        && (g - eg).abs() < 1e-5
                        && (b - 0.8).abs() < 1e-5
                        && (a - 0.9).abs() < 1e-5,
                    "pixel ({x},{y}) got ({r},{g},{b},{a}), expected ({er},{eg},0.8,0.9)"
                );
            }
        }
        drop(mapped);
        readback.unmap();
    }
}

#[test]
fn real_graphics_fragment_constant_struct_lowers_to_immediate_when_opted_in() {
    let default_opts = CompileOptions::default();
    let def_wgsl = compile_metallib_shader_to_wgsl(
        GRAPHICS_METALLIB,
        "cube_fragment",
        Some(ShaderStageKind::Fragment),
        &default_opts,
    )
    .expect("default cube_fragment wgsl");
    assert_eq!(def_wgsl.immediate_buffer, None);
    assert!(!def_wgsl.wgsl.contains("immediate_address_space"));
    assert!(!def_wgsl.wgsl.contains("var<immediate>"));

    let imm_opts = CompileOptions {
        max_immediate_bytes: air2_naga::MAX_IMMEDIATE_BYTES,
        ..Default::default()
    };
    let imm_wgsl = compile_metallib_shader_to_wgsl(
        GRAPHICS_METALLIB,
        "cube_fragment",
        Some(ShaderStageKind::Fragment),
        &imm_opts,
    )
    .expect("immediate cube_fragment wgsl");
    let imm = imm_wgsl
        .immediate_buffer
        .expect("cube_fragment small constant struct should promote to immediate");
    assert_eq!(imm.slot, 0);
    assert!(imm.size_bytes > 0 && imm.size_bytes <= air2_naga::MAX_IMMEDIATE_BYTES);
    assert!(imm_wgsl.bindings.is_empty());
    assert!(imm_wgsl.wgsl.starts_with("requires immediate_address_space;\n"));
    assert!(imm_wgsl.wgsl.contains("var<immediate>"));

    let parsed = naga::front::wgsl::parse_str(&imm_wgsl.wgsl)
        .unwrap_or_else(|e| panic!("cube_fragment immediate WGSL parse failed:\n{}", e.emit_to_string(&imm_wgsl.wgsl)));
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::IMMEDIATES,
    );
    validator
        .validate(&parsed)
        .unwrap_or_else(|e| panic!("cube_fragment immediate WGSL validate failed:\n{}", e.emit_to_string(&imm_wgsl.wgsl)));

    let imm_spv = compile_metallib_shader_to_spirv(
        GRAPHICS_METALLIB,
        "cube_fragment",
        Some(ShaderStageKind::Fragment),
        &imm_opts,
    )
    .expect("immediate cube_fragment spirv");
    assert_eq!(imm_spv.immediate_buffer, Some(imm));
    assert!(imm_spv.bindings.is_empty());
    let parsed_spv = roundtrip_validate_spirv(
        &imm_spv.words,
        naga::ShaderStage::Fragment,
        "cube_fragment",
    );
    assert!(
        parsed_spv
            .global_variables
            .iter()
            .any(|(_, gv)| gv.space == naga::AddressSpace::Immediate),
        "round-tripped SPIR-V must contain an Immediate (PushConstant) global"
    );
}

const COMPOSITOR_METALLIB: &[u8] = include_bytes!("fixtures/real_compositor_shaders.metallib");

fn maybe_run_spirv_val(words: &[u32], label: &str) {
    let Ok(status) = std::process::Command::new("spirv-val")
        .arg("--version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
    else {
        return;
    };
    if !status.success() {
        return;
    }
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let path = std::env::temp_dir().join(format!(
        "air2_compositor_{}_{}.spv",
        std::process::id(),
        label
    ));
    std::fs::write(&path, &bytes).expect("write temp spv");
    let out = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .arg(&path)
        .output()
        .expect("run spirv-val");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "spirv-val failed for {label}:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn spv_has_capability(words: &[u32], cap: u32) -> bool {
    let mut pos = 5usize;
    while pos < words.len() {
        let wc = (words[pos] >> 16) as usize;
        let op = (words[pos] & 0xFFFF) as u16;
        if op == 17 && wc == 2 && words[pos + 1] == cap {
            return true;
        }
        pos += wc;
    }
    false
}

fn spv_has_decoration(words: &[u32], dec: u32, operand: Option<u32>) -> bool {
    let mut pos = 5usize;
    while pos < words.len() {
        let wc = (words[pos] >> 16) as usize;
        let op = (words[pos] & 0xFFFF) as u16;
        if op == 71 && wc >= 3 && words[pos + 2] == dec {
            match operand {
                None => return true,
                Some(v) if wc >= 4 && words[pos + 3] == v => return true,
                _ => {}
            }
        }
        pos += wc;
    }
    false
}

fn spv_has_opcode(words: &[u32], opcode: u16) -> bool {
    let mut pos = 5usize;
    while pos < words.len() {
        let wc = (words[pos] >> 16) as usize;
        let op = (words[pos] & 0xFFFF) as u16;
        if op == opcode {
            return true;
        }
        pos += wc;
    }
    false
}

fn spv_has_exec_mode(words: &[u32], mode: u32) -> bool {
    let mut pos = 5usize;
    while pos < words.len() {
        let wc = (words[pos] >> 16) as usize;
        let op = (words[pos] & 0xFFFF) as u16;
        if op == 16 && wc >= 3 && words[pos + 2] == mode {
            return true;
        }
        pos += wc;
    }
    false
}

fn spv_has_subpass_data_image(words: &[u32]) -> bool {
    let mut pos = 5usize;
    while pos < words.len() {
        let wc = (words[pos] >> 16) as usize;
        let op = (words[pos] & 0xFFFF) as u16;
        // OpTypeImage: word[3] = Dim (SubpassData=6), word[7] = Sampled (2)
        if op == 25 && wc >= 9 && words[pos + 3] == 6 && words[pos + 7] == 2 {
            return true;
        }
        pos += wc;
    }
    false
}

#[test]
fn compositor_framebuffer_fetch_layered_clip_stencil_and_sample_id_spirv() {
    let archive = MetallibArchive::parse(COMPOSITOR_METALLIB).expect("parse compositor metallib");
    assert!(archive.functions.len() >= 10);

    let opts = CompileOptions::default();

    // 1. Framebuffer fetch [[color(0)]]
    let fb0 = compile_metallib_shader_to_spirv(
        COMPOSITOR_METALLIB,
        "fbfetch_invert_fs",
        Some(ShaderStageKind::Fragment),
        &opts,
    )
    .expect("fbfetch_invert_fs SPIR-V");
    assert_eq!(fb0.graphics.color_input_mask(), 0x1);
    assert_eq!(fb0.graphics.color_output_mask(), 0x1);
    assert_eq!(fb0.graphics.color_inputs[0].binding, air2_naga::INPUT_ATT_BINDING_BASE);
    assert!(spv_has_capability(&fb0.words, 40), "missing Capability InputAttachment");
    assert!(spv_has_subpass_data_image(&fb0.words), "missing SubpassData OpTypeImage");
    assert!(spv_has_decoration(&fb0.words, 43, Some(0)), "missing InputAttachmentIndex 0");
    assert!(spv_has_decoration(&fb0.words, 33, Some(64)), "missing Binding 64");
    assert!(spv_has_opcode(&fb0.words, 98), "missing OpImageRead for SubpassData");
    assert!(!spv_has_opcode(&fb0.words, 95), "OpImageFetch should be rewritten to OpImageRead");
    maybe_run_spirv_val(&fb0.words, "fbfetch_invert_fs");

    // 2. Multi-RT framebuffer fetch [[color(0)]], [[color(1)]]
    let fb_dual = compile_metallib_shader_to_spirv(
        COMPOSITOR_METALLIB,
        "fbfetch_dual_fs",
        Some(ShaderStageKind::Fragment),
        &opts,
    )
    .expect("fbfetch_dual_fs SPIR-V");
    assert_eq!(fb_dual.graphics.color_input_mask(), 0x3);
    assert_eq!(fb_dual.graphics.color_output_mask(), 0x3);
    assert!(spv_has_decoration(&fb_dual.words, 43, Some(0)));
    assert!(spv_has_decoration(&fb_dual.words, 43, Some(1)));
    assert!(spv_has_decoration(&fb_dual.words, 33, Some(64)));
    assert!(spv_has_decoration(&fb_dual.words, 33, Some(65)));
    maybe_run_spirv_val(&fb_dual.words, "fbfetch_dual_fs");

    // 3. Layered rendering [[render_target_array_index]] in VS and FS
    let lvs = compile_metallib_shader_to_spirv(
        COMPOSITOR_METALLIB,
        "layered_vs",
        Some(ShaderStageKind::Vertex),
        &opts,
    )
    .expect("layered_vs SPIR-V");
    assert!(lvs.graphics.uses_layer);
    assert!(spv_has_capability(&lvs.words, 69), "missing Capability ShaderLayer");
    assert!(spv_has_decoration(&lvs.words, 11, Some(9)), "missing BuiltIn Layer");
    maybe_run_spirv_val(&lvs.words, "layered_vs");

    let lfs = compile_metallib_shader_to_spirv(
        COMPOSITOR_METALLIB,
        "layered_fs",
        Some(ShaderStageKind::Fragment),
        &opts,
    )
    .expect("layered_fs SPIR-V");
    assert!(lfs.graphics.uses_layer);
    assert!(spv_has_capability(&lfs.words, 69), "missing Capability ShaderLayer");
    assert!(spv_has_decoration(&lfs.words, 11, Some(9)), "missing BuiltIn Layer");
    maybe_run_spirv_val(&lfs.words, "layered_fs");

    // 4. [[clip_distance]] array and scalar
    let cvs = compile_metallib_shader_to_spirv(
        COMPOSITOR_METALLIB,
        "clip_halfplane_vs",
        Some(ShaderStageKind::Vertex),
        &opts,
    )
    .expect("clip_halfplane_vs SPIR-V");
    assert_eq!(cvs.graphics.clip_distance_count, 2);
    assert!(spv_has_capability(&cvs.words, 32), "missing Capability ClipDistance");
    assert!(spv_has_decoration(&cvs.words, 11, Some(3)), "missing BuiltIn ClipDistance");
    maybe_run_spirv_val(&cvs.words, "clip_halfplane_vs");

    let csvs = compile_metallib_shader_to_spirv(
        COMPOSITOR_METALLIB,
        "clip_scalar_vs",
        Some(ShaderStageKind::Vertex),
        &opts,
    )
    .expect("clip_scalar_vs SPIR-V");
    assert_eq!(csvs.graphics.clip_distance_count, 1);
    assert!(spv_has_capability(&csvs.words, 32));
    assert!(spv_has_decoration(&csvs.words, 11, Some(3)));
    maybe_run_spirv_val(&csvs.words, "clip_scalar_vs");

    // 5. Fragment [[stencil]] export: fail-closed when disabled, valid SPV_EXT_shader_stencil_export when enabled
    let st_err = compile_metallib_shader_to_spirv(
        COMPOSITOR_METALLIB,
        "stencil_export_fs",
        Some(ShaderStageKind::Fragment),
        &opts,
    );
    assert!(st_err.is_err(), "stencil export must fail closed when allow_stencil_export=false");

    let st_opts = CompileOptions {
        allow_stencil_export: true,
        ..Default::default()
    };
    let st_ok = compile_metallib_shader_to_spirv(
        COMPOSITOR_METALLIB,
        "stencil_export_fs",
        Some(ShaderStageKind::Fragment),
        &st_opts,
    )
    .expect("stencil_export_fs SPIR-V");
    assert!(st_ok.graphics.writes_stencil);
    assert!(spv_has_capability(&st_ok.words, 5013), "missing Capability StencilExportEXT");
    assert!(spv_has_decoration(&st_ok.words, 11, Some(5014)), "missing BuiltIn FragStencilRefEXT");
    assert!(spv_has_exec_mode(&st_ok.words, 5027), "missing StencilRefReplacingEXT");
    maybe_run_spirv_val(&st_ok.words, "stencil_export_fs");

    // 6. MSAA [[sample_id]]
    let sid = compile_metallib_shader_to_spirv(
        COMPOSITOR_METALLIB,
        "sample_id_fs",
        Some(ShaderStageKind::Fragment),
        &opts,
    )
    .expect("sample_id_fs SPIR-V");
    assert!(spv_has_capability(&sid.words, 35), "missing Capability SampleRateShading");
    assert!(spv_has_decoration(&sid.words, 11, Some(18)), "missing BuiltIn SampleId");
    maybe_run_spirv_val(&sid.words, "sample_id_fs");

    // 7. WGSL backward compatibility (non-stencil compositor shaders compile cleanly to WGSL)
    for (name, stage) in [
        ("fs_quad_vs", ShaderStageKind::Vertex),
        ("fbfetch_invert_fs", ShaderStageKind::Fragment),
        ("fbfetch_dual_fs", ShaderStageKind::Fragment),
        ("layered_vs", ShaderStageKind::Vertex),
        ("layered_fs", ShaderStageKind::Fragment),
        ("clip_halfplane_vs", ShaderStageKind::Vertex),
        ("sample_id_fs", ShaderStageKind::Fragment),
        ("sample_tex2d_fs", ShaderStageKind::Fragment),
    ] {
        let w = compile_metallib_shader_to_wgsl(COMPOSITOR_METALLIB, name, Some(stage), &opts)
            .unwrap_or_else(|e| panic!("WGSL compile failed for {name}: {e}"));
        assert!(!w.wgsl.is_empty());
    }
}

#[test]
fn wgsl_framebuffer_fetch_emits_texture_load_at_frag_coord() {
    let opts = CompileOptions::default();

    let fb0 = compile_metallib_shader_to_wgsl(
        COMPOSITOR_METALLIB,
        "fbfetch_invert_fs",
        Some(ShaderStageKind::Fragment),
        &opts,
    )
    .expect("fbfetch_invert_fs WGSL");
    assert_eq!(fb0.color_input_mask(), 0x1);
    assert_eq!(fb0.graphics.color_inputs.len(), 1);
    assert_eq!(fb0.graphics.color_inputs[0].group, 1);
    assert_eq!(fb0.graphics.color_inputs[0].binding, air2_naga::INPUT_ATT_BINDING_BASE);
    assert!(
        fb0.wgsl.contains("@group(1) @binding(64)"),
        "expected @group(1) @binding(64) input attachment in WGSL:\n{}",
        fb0.wgsl
    );
    assert!(
        fb0.wgsl.contains("texture_2d<f32>"),
        "expected texture_2d<f32> input attachment in WGSL:\n{}",
        fb0.wgsl
    );
    assert!(
        fb0.wgsl.contains("@builtin(position)"),
        "expected @builtin(position) for WGSL framebuffer fetch:\n{}",
        fb0.wgsl
    );
    assert!(
        fb0.wgsl.contains("textureLoad("),
        "expected textureLoad() for WGSL framebuffer fetch:\n{}",
        fb0.wgsl
    );
    let parsed0 = naga::front::wgsl::parse_str(&fb0.wgsl)
        .unwrap_or_else(|e| panic!("WGSL parse failed for fbfetch_invert_fs: {e}\n{}", fb0.wgsl));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&parsed0)
    .unwrap_or_else(|e| panic!("WGSL validate failed for fbfetch_invert_fs: {e}\n{}", fb0.wgsl));

    let fb_dual = compile_metallib_shader_to_wgsl(
        COMPOSITOR_METALLIB,
        "fbfetch_dual_fs",
        Some(ShaderStageKind::Fragment),
        &opts,
    )
    .expect("fbfetch_dual_fs WGSL");
    assert_eq!(fb_dual.color_input_mask(), 0x3);
    assert!(fb_dual.wgsl.contains("diagnostic(off, derivative_uniformity);"));
    assert!(fb_dual.wgsl.contains("@group(1) @binding(64)"));
    assert!(fb_dual.wgsl.contains("@group(1) @binding(65)"));
    assert!(fb_dual.wgsl.contains("@builtin(position)"));
    assert!(fb_dual.wgsl.contains("textureLoad("));
    let parsed1 = naga::front::wgsl::parse_str(&fb_dual.wgsl)
        .unwrap_or_else(|e| panic!("WGSL parse failed for fbfetch_dual_fs: {e}\n{}", fb_dual.wgsl));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&parsed1)
    .unwrap_or_else(|e| panic!("WGSL validate failed for fbfetch_dual_fs: {e}\n{}", fb_dual.wgsl));
}

#[test]
fn default_lower_shader_framebuffer_fetch_to_spirv_uses_zero_subpass_coord() {
    let archive = MetallibArchive::parse(COMPOSITOR_METALLIB).expect("parse compositor metallib");
    let mf = archive
        .find_function("fbfetch_invert_fs")
        .expect("find fbfetch_invert_fs");
    let air = air2_core::bitcode::parse_bitcode(mf.bitcode).expect("parse bitcode");
    let lowered = air2_naga::lower_shader(
        &air,
        "fbfetch_invert_fs",
        Some(ShaderStageKind::Fragment),
        &CompileOptions::default(),
    )
    .expect("lower fbfetch_invert_fs with default options");

    // WGSL backend must still emit frag_pos-based textureLoad.
    let wgsl = air2_naga::to_wgsl(&lowered).expect("to_wgsl");
    assert!(wgsl.contains("textureLoad("), "WGSL must keep textureLoad:\n{wgsl}");
    assert!(wgsl.contains("@builtin(position)"), "WGSL must keep @builtin(position):\n{wgsl}");

    // SPIR-V backend must rewrite SubpassData OpImageRead to use constant `(0, 0)` ivec2 coords.
    let words = air2_naga::to_spirv(&lowered).expect("to_spirv");
    maybe_run_spirv_val(&words, "default_lower_fbfetch_invert_fs");

    let mut i32_ty = None;
    let mut ivec2_ty = None;
    let mut i32_zeros = std::collections::HashSet::new();
    let mut ivec2_zeros = std::collections::HashSet::new();
    let mut image_read_coords = Vec::new();
    let mut pos = 5usize;
    while pos < words.len() {
        let wc = (words[pos] >> 16) as usize;
        let op = (words[pos] & 0xFFFF) as u16;
        let inst = &words[pos..pos + wc];
        match op {
            21 if wc == 4 && inst[2] == 32 && inst[3] == 1 => {
                i32_ty.get_or_insert(inst[1]);
            }
            23 if wc == 4 && inst[3] == 2 && i32_ty == Some(inst[2]) => {
                ivec2_ty.get_or_insert(inst[1]);
            }
            43 if wc == 4 && i32_ty == Some(inst[1]) && inst[3] == 0 => {
                i32_zeros.insert(inst[2]);
            }
            44 if wc == 5
                && ivec2_ty == Some(inst[1])
                && i32_zeros.contains(&inst[3])
                && i32_zeros.contains(&inst[4]) =>
            {
                ivec2_zeros.insert(inst[2]);
            }
            46 if wc == 3 && ivec2_ty == Some(inst[1]) => {
                ivec2_zeros.insert(inst[2]);
            }
            98 if wc >= 5 => {
                image_read_coords.push(inst[4]);
            }
            _ => {}
        }
        pos += wc;
    }
    assert!(
        !image_read_coords.is_empty(),
        "expected OpImageRead in patched SPIR-V"
    );
    for coord_id in image_read_coords {
        assert!(
            ivec2_zeros.contains(&coord_id),
            "SubpassData OpImageRead coord %{coord_id} must be constant ivec2(0, 0), zeros={ivec2_zeros:?}"
        );
    }
}

#[test]
fn wgsl_storage_texture_format_specialization() {
    use air2_naga::{storage_format_from_mtl_pixel_format, StorageFormat};

    assert_eq!(storage_format_from_mtl_pixel_format(70), Some(StorageFormat::Rgba8Unorm));
    assert_eq!(storage_format_from_mtl_pixel_format(80), Some(StorageFormat::Bgra8Unorm));
    assert_eq!(storage_format_from_mtl_pixel_format(115), Some(StorageFormat::Rgba16Float));
    assert_eq!(storage_format_from_mtl_pixel_format(125), Some(StorageFormat::Rgba32Float));
    assert_eq!(storage_format_from_mtl_pixel_format(55), Some(StorageFormat::R32Float));
    assert_eq!(storage_format_from_mtl_pixel_format(0), None);

    for (fmt, expected_wgsl) in [
        (StorageFormat::Rgba16Float, "texture_storage_2d<rgba16float,write>"),
        (StorageFormat::Rgba8Unorm, "texture_storage_2d<rgba8unorm,write>"),
        (StorageFormat::Bgra8Unorm, "texture_storage_2d<bgra8unorm,write>"),
        (StorageFormat::Rgba32Float, "texture_storage_2d<rgba32float,write>"),
    ] {
        let mut opts = CompileOptions {
            workgroup_size: [8, 8, 1],
            ..Default::default()
        };
        opts.storage_texture_formats.insert(1, fmt);
        let compiled = compile_metallib_shader_to_wgsl(
            GRAPHICS_METALLIB,
            "texture_invert_compute",
            Some(ShaderStageKind::Compute),
            &opts,
        )
        .unwrap_or_else(|e| panic!("WGSL compile failed for {fmt:?}: {e}"));
        assert!(
            compiled.wgsl.contains(expected_wgsl),
            "expected '{expected_wgsl}' in specialized WGSL:\n{}",
            compiled.wgsl
        );
        let out_tex = compiled
            .graphics
            .textures
            .iter()
            .find(|t| t.metal_slot == 1)
            .expect("missing slot 1 storage texture reflection");
        assert!(out_tex.is_storage);
        assert_eq!(out_tex.storage_format, Some(fmt));

        let parsed = naga::front::wgsl::parse_str(&compiled.wgsl)
            .unwrap_or_else(|e| panic!("WGSL parse failed for {fmt:?}: {e}\n{}", compiled.wgsl));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&parsed)
        .unwrap_or_else(|e| panic!("WGSL validate failed for {fmt:?}: {e}\n{}", compiled.wgsl));
    }
}
