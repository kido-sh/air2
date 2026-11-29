// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! End-to-end verification of `air2naga`:
//! - Parses real unmodified Apple Metal 4.1 `.metallib` binaries compiled on macOS.
//! - Lowers directly to validated `naga::Module` IR -> BOTH WebGPU WGSL and SPIR-V.
//! - Executes all 6 real kernels on a real WebGPU device (`wgpu`) and verifies exact
//!   numerical outputs against CPU reference implementations.
//! - Exercises malformed / untrusted guest inputs to confirm safe error handling.

use std::collections::BTreeMap;

use air2_naga::{
    compile_air_bitcode, compile_metallib_kernel_to_naga, list_metallib_compute_kernels, to_wgsl,
    CompileOptions, FunctionConstantValue, MetallibArchive, SubgroupMatrixTier,
};

const REAL_METALLIB: &[u8] = include_bytes!("fixtures/real_apple_kernels.metallib");

fn f32_slice_to_bytes(s: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 4);
    for &v in s {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32_slice_to_bytes(s: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 4);
    for &v in s {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_f32_vec(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn bytes_to_u32_vec(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let frac = bits & 0x007F_FFFF;
    if exp > 15 {
        return sign | 0x7C00;
    }
    if exp < -14 {
        return sign;
    }
    let h_exp = ((exp + 15) as u16) << 10;
    let h_frac = (frac >> 13) as u16;
    sign | h_exp | h_frac
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

#[cfg(not(target_arch = "wasm32"))]
struct WgpuHarness {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

#[cfg(not(target_arch = "wasm32"))]
impl WgpuHarness {
    fn try_new() -> Option<Self> {
        Self::try_new_with_subgroups(false)
    }

    fn try_new_with_subgroups(require_subgroups: bool) -> Option<Self> {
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
                    panic!("AIR2_REQUIRE_WEBGPU=1 set but failed to obtain WebGPU adapter: {e}");
                }
                eprintln!("[air2-naga] skipping WebGPU execution test: no adapter available ({e})");
                return None;
            }
        };
        let mut required_features = wgpu::Features::empty();
        if require_subgroups {
            if !adapter.features().contains(wgpu::Features::SUBGROUP) {
                eprintln!("[air2-naga] skipping subgroup WebGPU test: adapter lacks SUBGROUP feature");
                return None;
            }
            required_features |= wgpu::Features::SUBGROUP;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("air2-naga-test"),
            required_features,
            ..Default::default()
        }))
        .expect("failed to create WebGPU device");
        Some(Self { device, queue })
    }

    fn run_compute(
        &self,
        wgsl: &str,
        entry_point: &str,
        buffers: &[(u32, &[u8], bool)], // (binding, init_bytes, readback)
        dispatch: [u32; 3],
    ) -> BTreeMap<u32, Vec<u8>> {
        // W3C WGSL (Chrome/Safari) requires `enable subgroups;`, whereas wgpu 30.0's
        // Naga WGSL frontend enables subgroups via `Features::SUBGROUP` without the
        // directive (gfx-rs/wgpu#5555). Strip the directive only when feeding wgpu.
        let wgpu_wgsl = wgsl
            .strip_prefix("enable subgroups;\n")
            .unwrap_or(wgsl);
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(entry_point),
                source: wgpu::ShaderSource::Wgsl(wgpu_wgsl.into()),
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: None,
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            });

        let mut gpu_bufs: Vec<(u32, wgpu::Buffer, usize, bool)> = Vec::new();
        for &(binding, init_bytes, readback) in buffers {
            let aligned_len = init_bytes.len().max(4).next_multiple_of(4);
            let mut padded = init_bytes.to_vec();
            padded.resize(aligned_len, 0);
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("air2-storage"),
                size: padded.len() as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&buf, 0, &padded);
            gpu_bufs.push((binding, buf, init_bytes.len(), readback));
        }

        let entries: Vec<wgpu::BindGroupEntry<'_>> = gpu_bufs
            .iter()
            .map(|(binding, buf, _, _)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: buf.as_entire_binding(),
            })
            .collect();
        let bgl = pipeline.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("air2-bg"),
            layout: &bgl,
            entries: &entries,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("air2-enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(entry_point),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(dispatch[0], dispatch[1], dispatch[2]);
        }

        let mut staging: Vec<(u32, wgpu::Buffer, usize)> = Vec::new();
        for (binding, buf, orig_len, readback) in &gpu_bufs {
            if *readback {
                let sbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("air2-readback"),
                    size: buf.size(),
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                encoder.copy_buffer_to_buffer(buf, 0, &sbuf, 0, buf.size());
                staging.push((*binding, sbuf, *orig_len));
            }
        }
        self.queue.submit(Some(encoder.finish()));

        let mut results = BTreeMap::new();
        for (binding, sbuf, orig_len) in staging {
            let slice = sbuf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("wgpu poll failed");
            rx.recv().unwrap().expect("map_async failed");
            let mapped = slice.get_mapped_range().expect("get_mapped_range failed");
            results.insert(binding, mapped[..orig_len].to_vec());
            drop(mapped);
            sbuf.unmap();
        }
        results
    }
}

#[test]
fn real_metallib_lists_all_six_kernels_and_emits_wgsl_and_spirv() {
    let mut kernels = list_metallib_compute_kernels(REAL_METALLIB).expect("parse real metallib");
    kernels.sort();
    assert_eq!(
        kernels,
        vec![
            "half_scale_add",
            "mandelbrot",
            "math_intrinsics",
            "matmul_tiled",
            "saxpy_fc",
            "vec_add",
        ]
    );

    for name in &kernels {
        let wg = match name.as_str() {
            "matmul_tiled" | "mandelbrot" => [16, 16, 1],
            _ => [64, 1, 1],
        };
        let opts = CompileOptions {
            workgroup_size: wg,
            emit_overrides_for_unspecified: true,
            ..Default::default()
        };
        let lowered = compile_metallib_kernel_to_naga(REAL_METALLIB, name, &opts)
            .unwrap_or_else(|e| panic!("air2naga failed for {name}: {e}"));
        let wgsl = to_wgsl(&lowered).unwrap_or_else(|e| panic!("to_wgsl failed for {name}: {e}"));
        assert!(wgsl.contains("@compute"), "WGSL missing @compute for {name}");
        assert!(
            wgsl.contains(&format!("fn {name}")),
            "WGSL missing entry point {name}"
        );
        if name == "saxpy_fc" {
            assert!(
                wgsl.contains("@id(0) override") && wgsl.contains("@id(1) override"),
                "expected WGSL pipeline overrides for saxpy_fc:\n{wgsl}"
            );
        }

        // Verify the EXACT same `naga::Module` ALSO emits valid SPIR-V via `naga::back::spv`!
        let (spv_mod, spv_info) = naga::back::pipeline_constants::process_overrides(
            &lowered.module,
            &lowered.module_info,
            Some((naga::ShaderStage::Compute, &lowered.entry_point)),
            &naga::back::PipelineConstants::default(),
        )
        .unwrap_or_else(|e| panic!("process_overrides failed for {name}: {e}"));
        let spv = naga::back::spv::write_vec(
            &spv_mod,
            &spv_info,
            &naga::back::spv::Options {
                lang_version: (1, 3),
                ..Default::default()
            },
            Some(&naga::back::spv::PipelineOptions {
                shader_stage: naga::ShaderStage::Compute,
                entry_point: lowered.entry_point.clone(),
            }),
        )
        .unwrap_or_else(|e| panic!("naga::back::spv failed for {name}: {e}"));
        assert!(spv.len() > 20, "SPIR-V too short for {name}");
        assert_eq!(spv[0], 0x0723_0203, "invalid SPIR-V magic for {name}");
        #[cfg(feature = "spv")]
        {
            let spv2 = air2_naga::to_spirv(&lowered).expect("air2_naga::to_spirv");
            assert_eq!(spv, spv2);
        }
        println!(
            "[air2naga] {name:16} -> WGSL {:4} bytes | SPIR-V {:4} words | bindings={}",
            wgsl.len(),
            spv.len(),
            lowered.bindings.len()
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn real_webgpu_execution_all_six_apple_metallib_kernels() {
    let Some(gpu) = WgpuHarness::try_new() else {
        return;
    };

    // 1. vec_add (1024 floats)
    {
        let n: u32 = 1024;
        let a: Vec<f32> = (0..n).map(|i| (i as f32) * 1.25 - 50.0).collect();
        let b: Vec<f32> = (0..n).map(|i| (i as f32) * -0.5 + 17.5).collect();
        let out = vec![0.0f32; n as usize];

        let opts = CompileOptions {
            workgroup_size: [64, 1, 1],
            ..Default::default()
        };
        let lowered = compile_metallib_kernel_to_naga(REAL_METALLIB, "vec_add", &opts).unwrap();
        let wgsl = to_wgsl(&lowered).unwrap();
        let res = gpu.run_compute(
            &wgsl,
            "vec_add",
            &[
                (0, &f32_slice_to_bytes(&a), false),
                (1, &f32_slice_to_bytes(&b), false),
                (2, &f32_slice_to_bytes(&out), true),
                (3, &u32_slice_to_bytes(&[n]), false),
            ],
            [n.div_ceil(64), 1, 1],
        );
        let got = bytes_to_f32_vec(&res[&2]);
        for i in 0..n as usize {
            assert_eq!(got[i], a[i] + b[i], "vec_add mismatch at {i}");
        }
        println!(
            "[WebGPU PASS] vec_add ({n} elems): sample[0]={} sample[1023]={}",
            got[0], got[1023]
        );
    }

    // 2. saxpy_fc with function constants (BOTH USE_BIAS=false AND USE_BIAS=true)
    for (use_bias, bias_val) in [(false, 0.0f32), (true, 3.25f32)] {
        let n: u32 = 512;
        let alpha = 2.5f32;
        let x: Vec<f32> = (0..n).map(|i| (i as f32) * 0.1).collect();
        let y_init: Vec<f32> = (0..n).map(|i| (i as f32) * -0.25 + 1.0).collect();

        let mut fcs = BTreeMap::new();
        fcs.insert(0, FunctionConstantValue::Bool(use_bias));
        fcs.insert(1, FunctionConstantValue::F32(bias_val));
        let opts = CompileOptions {
            workgroup_size: [64, 1, 1],
            function_constants: fcs,
            ..Default::default()
        };
        let lowered = compile_metallib_kernel_to_naga(REAL_METALLIB, "saxpy_fc", &opts).unwrap();
        let wgsl = to_wgsl(&lowered).unwrap();
        let res = gpu.run_compute(
            &wgsl,
            "saxpy_fc",
            &[
                (0, &f32_slice_to_bytes(&x), false),
                (1, &f32_slice_to_bytes(&y_init), true),
                (2, &f32_slice_to_bytes(&[alpha]), false),
                (3, &u32_slice_to_bytes(&[n]), false),
            ],
            [n.div_ceil(64), 1, 1],
        );
        let got = bytes_to_f32_vec(&res[&1]);
        for i in 0..n as usize {
            let expected = alpha.mul_add(x[i], y_init[i]) + if use_bias { bias_val } else { 0.0 };
            assert!(
                (got[i] - expected).abs() < 1e-5,
                "saxpy_fc(bias={use_bias}) mismatch at {i}: got {} expected {}",
                got[i],
                expected
            );
        }
        println!(
            "[WebGPU PASS] saxpy_fc(USE_BIAS={use_bias}, BIAS={bias_val}): sample[0]={} sample[511]={}",
            got[0], got[511]
        );
    }

    // 3. matmul_tiled (64x64 using 16x16 threadgroup shared memory + 2 barriers per tile!)
    {
        let n: u32 = 64;
        let nn = (n * n) as usize;
        let a: Vec<f32> = (0..nn).map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.25).collect();
        let b: Vec<f32> = (0..nn).map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * 0.25).collect();
        let c_init = vec![0.0f32; nn];

        let opts = CompileOptions {
            workgroup_size: [16, 16, 1],
            ..Default::default()
        };
        let lowered =
            compile_metallib_kernel_to_naga(REAL_METALLIB, "matmul_tiled", &opts).unwrap();
        let wgsl = to_wgsl(&lowered).unwrap();
        let res = gpu.run_compute(
            &wgsl,
            "matmul_tiled",
            &[
                (0, &f32_slice_to_bytes(&a), false),
                (1, &f32_slice_to_bytes(&b), false),
                (2, &f32_slice_to_bytes(&c_init), true),
                (3, &u32_slice_to_bytes(&[n]), false),
            ],
            [n.div_ceil(16), n.div_ceil(16), 1],
        );
        let got = bytes_to_f32_vec(&res[&2]);
        let mut max_err = 0.0f32;
        for row in 0..n as usize {
            for col in 0..n as usize {
                let mut ref_acc = 0.0f32;
                for k in 0..n as usize {
                    ref_acc = a[row * n as usize + k].mul_add(b[k * n as usize + col], ref_acc);
                }
                let err = (got[row * n as usize + col] - ref_acc).abs();
                if err > max_err {
                    max_err = err;
                }
                assert!(
                    err < 1e-4,
                    "matmul_tiled mismatch at ({row},{col}): got {} expected {ref_acc}",
                    got[row * n as usize + col]
                );
            }
        }
        println!(
            "[WebGPU PASS] matmul_tiled ({n}x{n}, 16x16 threadgroup tiles): max_err={max_err:.2e} C[0,0]={} C[63,63]={}",
            got[0],
            got[nn - 1]
        );
    }

    // 4. mandelbrot (64x64 RGBA8 framebuffer)
    {
        let w: u32 = 64;
        let h: u32 = 64;
        let max_iter: u32 = 64;
        let fb_init = vec![0u32; (w * h) as usize];

        let opts = CompileOptions {
            workgroup_size: [16, 16, 1],
            ..Default::default()
        };
        let lowered = compile_metallib_kernel_to_naga(REAL_METALLIB, "mandelbrot", &opts).unwrap();
        let wgsl = to_wgsl(&lowered).unwrap();
        let res = gpu.run_compute(
            &wgsl,
            "mandelbrot",
            &[
                (0, &u32_slice_to_bytes(&fb_init), true),
                (1, &u32_slice_to_bytes(&[w]), false),
                (2, &u32_slice_to_bytes(&[h]), false),
                (3, &u32_slice_to_bytes(&[max_iter]), false),
            ],
            [w.div_ceil(16), h.div_ceil(16), 1],
        );
        let got = bytes_to_u32_vec(&res[&0]);
        let mut inside_count = 0usize;
        for gy in 0..h {
            for gx in 0..w {
                let cx = -2.0f32 + 3.0f32 * ((gx as f32) / (w as f32));
                let cy = -1.2f32 + 2.4f32 * ((gy as f32) / (h as f32));
                let mut x = 0.0f32;
                let mut y = 0.0f32;
                let mut iter = 0u32;
                while iter < max_iter {
                    let x2 = x * x;
                    let y2 = y * y;
                    if x2 + y2 > 4.0f32 {
                        break;
                    }
                    let ny = 2.0f32 * x * y + cy;
                    x = x2 - y2 + cx;
                    y = ny;
                    iter += 1;
                }
                if iter == max_iter {
                    inside_count += 1;
                }
                let r = if iter == max_iter { 0 } else { (iter * 9) & 255 };
                let g = if iter == max_iter { 0 } else { (iter * 15) & 255 };
                let b = if iter == max_iter { 0 } else { (iter * 23) & 255 };
                let expected = r | (g << 8) | (b << 16) | (255u32 << 24);
                let px = got[(gy * w + gx) as usize];
                assert_eq!(px, expected, "mandelbrot mismatch at ({gx},{gy})");
            }
        }
        assert!(inside_count > 500, "mandelbrot set should cover center pixels");
        println!(
            "[WebGPU PASS] mandelbrot ({w}x{h} RGBA8): 4096/4096 pixels bit-exact ({inside_count} interior pixels)"
        );
    }

    // 5. math_intrinsics (fma, sqrt, rsqrt, exp, sin, cos, fabs)
    {
        let n: u32 = 256;
        let inp: Vec<f32> = (0..n).map(|i| (i as f32) * 0.05 - 6.0).collect();
        let out_init = vec![0.0f32; n as usize];

        let opts = CompileOptions {
            workgroup_size: [64, 1, 1],
            ..Default::default()
        };
        let lowered =
            compile_metallib_kernel_to_naga(REAL_METALLIB, "math_intrinsics", &opts).unwrap();
        let wgsl = to_wgsl(&lowered).unwrap();
        let res = gpu.run_compute(
            &wgsl,
            "math_intrinsics",
            &[
                (0, &f32_slice_to_bytes(&inp), false),
                (1, &f32_slice_to_bytes(&out_init), true),
                (2, &u32_slice_to_bytes(&[n]), false),
            ],
            [n.div_ceil(64), 1, 1],
        );
        let got = bytes_to_f32_vec(&res[&1]);
        let mut max_err = 0.0f32;
        for i in 0..n as usize {
            let v = inp[i];
            let s = (v.abs() + 1.0f32).sqrt();
            let rs = 1.0f32 / (v.abs() + 1.0f32).sqrt();
            let e = (v * 0.25f32).exp();
            let sc = v.sin() + v.cos();
            let expected = s.mul_add(rs, e + sc);
            let err = (got[i] - expected).abs();
            if err > max_err {
                max_err = err;
            }
            assert!(
                err < 1e-4,
                "math_intrinsics mismatch at {i}: got {} expected {expected}",
                got[i]
            );
        }
        println!("[WebGPU PASS] math_intrinsics ({n} elems): max_err={max_err:.2e}");
    }

    // 6. half_scale_add (f16 unpack2x16float / pack2x16float + race-free atomic CAS sub-word stores across 256 concurrent threads!)
    {
        let n: u32 = 256;
        let mut a_bytes = Vec::with_capacity((n * 2) as usize);
        let mut b_bytes = Vec::with_capacity((n * 2) as usize);
        let mut a_vals = Vec::with_capacity(n as usize);
        let mut b_vals = Vec::with_capacity(n as usize);
        for i in 0..n {
            let av = ((i % 16) as f32) * 0.5 - 2.0;
            let bv = ((i % 8) as f32) * 0.25 + 1.0;
            let ah = f32_to_f16_bits(av);
            let bh = f32_to_f16_bits(bv);
            a_vals.push(f16_bits_to_f32(ah));
            b_vals.push(f16_bits_to_f32(bh));
            a_bytes.extend_from_slice(&ah.to_le_bytes());
            b_bytes.extend_from_slice(&bh.to_le_bytes());
        }
        let out_bytes = vec![0u8; (n * 2) as usize];
        let opts = CompileOptions {
            workgroup_size: [64, 1, 1],
            ..Default::default()
        };
        let lowered =
            compile_metallib_kernel_to_naga(REAL_METALLIB, "half_scale_add", &opts).unwrap();
        let wgsl = to_wgsl(&lowered).unwrap();
        assert!(
            wgsl.contains("atomicCompareExchangeWeak"),
            "expected race-free atomic CAS loop for concurrent f16 stores in WGSL:\n{wgsl}"
        );
        let res = gpu.run_compute(
            &wgsl,
            "half_scale_add",
            &[
                (0, &a_bytes, false),
                (1, &b_bytes, false),
                (2, &out_bytes, true),
                (3, &u32_slice_to_bytes(&[n]), false),
            ],
            [n.div_ceil(64), 1, 1],
        );
        let out_raw = &res[&2];
        for i in 0..n as usize {
            let got_h = u16::from_le_bytes([out_raw[i * 2], out_raw[i * 2 + 1]]);
            let got_f = f16_bits_to_f32(got_h);
            let expected = a_vals[i] * 2.0 + b_vals[i];
            assert_eq!(got_f, expected, "half_scale_add mismatch at gid={i}");
        }
        let sample0 = f16_bits_to_f32(u16::from_le_bytes([out_raw[0], out_raw[1]]));
        let sample255 = f16_bits_to_f32(u16::from_le_bytes([out_raw[510], out_raw[511]]));
        println!(
            "[WebGPU PASS] half_scale_add (256 concurrent f16 threads, atomic CAS): out[0]={sample0} out[255]={sample255}"
        );
    }
}

#[test]
fn untrusted_malformed_inputs_never_panic() {
    let cases: Vec<Vec<u8>> = vec![
        vec![],
        vec![0u8; 4],
        b"MTLB".to_vec(),
        vec![0x42, 0x43, 0xC0, 0xDE],
        vec![0x42, 0x43, 0xC0, 0xDE, 0xFF, 0xFF, 0xFF, 0xFF],
        vec![0xDE, 0xC0, 0x17, 0x0B, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0],
        vec![0xCA, 0xFE, 0xBA, 0xBE, 0xFF, 0xFF, 0xFF, 0xFF],
        vec![0xCA, 0xFE, 0xBA, 0xBF, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ];
    for (i, data) in cases.iter().enumerate() {
        assert!(
            MetallibArchive::parse(data).is_err(),
            "malformed case {i} unexpectedly parsed as metallib"
        );
        assert!(
            compile_air_bitcode(data, "k", &CompileOptions::default()).is_err(),
            "malformed case {i} unexpectedly compiled as bitcode"
        );
    }

    // Truncated prefixes of the real metallib must cleanly return Err.
    for cut in [0, 1, 16, 44, 87, 88, 100, 256, 1024] {
        assert!(MetallibArchive::parse(&REAL_METALLIB[..cut]).is_err());
    }
}

#[test]
fn external_metallib_compatibility_survey() {
    let Ok(path) = std::env::var("AIR2_TEST_METALLIB") else {
        return;
    };
    let data = std::fs::read(&path).expect("failed to read AIR2_TEST_METALLIB");
    let archive = MetallibArchive::parse(&data).expect("failed to parse external metallib");
    let compute: Vec<_> = archive
        .functions
        .iter()
        .filter(|f| f.fn_type == air2_naga::METALLIB_FN_COMPUTE)
        .collect();

    let mut bitcode_ok = 0usize;
    let mut lowered_ok = 0usize;
    let mut wgsl_ok = 0usize;
    let mut err_buckets: BTreeMap<String, (usize, String)> = BTreeMap::new();
    let families: &[(&str, fn(&str) -> bool)] = &[
        ("copy", |n| n.contains("copy")),
        ("binary", |n| {
            n.starts_with("vv_")
                || n.starts_with("vs_")
                || n.starts_with("sv_")
                || n.starts_with("g1_")
                || n.starts_with("g2_")
                || n.starts_with("g3_")
                || n.starts_with("gn")
                || n.starts_with("mb_")
        }),
        ("unary", |n| n.starts_with("v_") || n.starts_with("v2_") || n.starts_with("gn1_") || n.starts_with("gn2_") || n.starts_with("gn4_")),
        ("reduce", |n| n.contains("reduce")),
        ("softmax", |n| n.contains("softmax")),
        ("gemv", |n| n.starts_with("gemv_")),
        ("affine_qmv", |n| n.contains("affine_qmv")),
        ("steel_gemm", |n| n.contains("steel_gemm")),
        ("sdpa", |n| n.contains("sdpa")),
    ];
    let mut fam_stats: Vec<(usize, usize)> = vec![(0, 0); families.len()];
    let tier = std::env::var("AIR2_TEST_TIER")
        .ok()
        .and_then(|s| SubgroupMatrixTier::from_name(&s))
        .unwrap_or(SubgroupMatrixTier::Subgroups);
    let opts = CompileOptions {
        workgroup_size: [64, 1, 1],
        matrix_tier: tier,
        ..Default::default()
    };

    for mf in &compute {
        let mut ok_this = false;
        match air2_naga::unwrap_bitcode_slice(mf.bitcode)
            .and_then(air2_core::bitcode::parse_bitcode)
        {
            Ok(air) => {
                bitcode_ok += 1;
                match air2_naga::lower_kernel(&air, mf.name, &opts) {
                    Ok(lowered) => {
                        lowered_ok += 1;
                        match to_wgsl(&lowered) {
                            Ok(_) => {
                                wgsl_ok += 1;
                                ok_this = true;
                            }
                            Err(e) => {
                                let key = format!("wgsl: {}", summarize_err(&e.to_string()));
                                err_buckets
                                    .entry(key)
                                    .and_modify(|v| v.0 += 1)
                                    .or_insert_with(|| (1, mf.name.to_string()));
                            }
                        }
                    }
                    Err(e) => {
                        let key = summarize_err(&e.to_string());
                        err_buckets
                            .entry(key)
                            .and_modify(|v| v.0 += 1)
                            .or_insert_with(|| (1, mf.name.to_string()));
                    }
                }
            }
            Err(e) => {
                let key = summarize_err(&e.to_string());
                err_buckets
                    .entry(key)
                    .and_modify(|v| v.0 += 1)
                    .or_insert_with(|| (1, mf.name.to_string()));
            }
        }
        for (fi, &(_, pred)) in families.iter().enumerate() {
            if pred(mf.name) {
                fam_stats[fi].0 += 1;
                if ok_this {
                    fam_stats[fi].1 += 1;
                }
            }
        }
    }

    println!(
        "[external metallib tier={}] total_compute={} bitcode_parsed={} naga_validated={} wgsl_emitted={} ({:.2}%)",
        tier.as_str(),
        compute.len(),
        bitcode_ok,
        lowered_ok,
        wgsl_ok,
        100.0 * (wgsl_ok as f64) / (compute.len().max(1) as f64)
    );
    for (fi, &(fname, _)) in families.iter().enumerate() {
        let (tot, pass) = fam_stats[fi];
        if tot > 0 {
            println!(
                "  family {:12}: {:5}/{:5} ({:6.2}%)",
                fname,
                pass,
                tot,
                100.0 * (pass as f64) / (tot as f64)
            );
        }
    }
    let mut ranked: Vec<_> = err_buckets.into_iter().collect();
    ranked.sort_by_key(|a| std::cmp::Reverse(a.1 .0));
    for (msg, (cnt, sample)) in ranked.iter().take(30) {
        println!("  [{cnt:4}] {msg}  [e.g. {sample}]");
    }
}

fn summarize_err(s: &str) -> String {
    let first_line = s.lines().next().unwrap_or(s);
    if first_line.len() > 110 {
        format!("{}...", &first_line[..110])
    } else {
        first_line.to_string()
    }
}

#[test]
fn context_wgsl_backend_compiles_real_metallib() {
    use std::sync::Arc;
    use air2_core::{CompilerContext, TargetCaps, TargetProfile, INPUT_METALLIB, TARGET_WGSL};

    let ctx = CompilerContext::new();
    ctx.register_backend(Arc::new(air2_naga::WgslBackend::default())).unwrap();
    let caps = TargetCaps::from_profile(TargetProfile::WebGpu);
    let out = ctx
        .compile(REAL_METALLIB, INPUT_METALLIB, TARGET_WGSL, "vec_add", &caps)
        .expect("context WGSL compile");
    let wgsl = String::from_utf8(out.bytes).expect("utf8 wgsl");
    assert!(wgsl.contains("@compute"));
    assert!(wgsl.contains("fn vec_add"));
    assert_eq!(out.binding_mask, 0b1111);
}

fn build_synthetic_mma_8x8_air_module(transpose_b: bool) -> air2_core::air_ir::AirModule {
    use air2_core::air_ir::*;

    // Types:
    // 0: void
    // 1: i1
    // 2: i32
    // 3: i64
    // 4: f32
    // 5: ptr<f32, addrspace(1)>
    // 6: ptr<i32, addrspace(1)>
    // 7: <64 x f32> (opaque Metal simdgroup_matrix_8x8<f32>)
    // 8: <2 x i32>  (origin)
    // 9: fn(ptr, ptr, ptr, ptr, ptr, i32) -> void
    // 10: fn(i32) -> i1 (air.is_uniform.i32)
    // 11: fn(ptr, i64, <2 x i32>, i1) -> <64 x f32> (load)
    // 12: fn(<64 x f32>, <64 x f32>, <64 x f32>) -> <64 x f32> (mac)
    // 13: fn(<64 x f32>, ptr, i64, <2 x i32>, i1) -> void (store)
    let types = vec![
        AirType::Void,
        AirType::Int(1),
        AirType::Int(32),
        AirType::Int(64),
        AirType::Float,
        AirType::Pointer {
            pointee: Some(4),
            addr_space: 1,
        },
        AirType::Pointer {
            pointee: Some(2),
            addr_space: 1,
        },
        AirType::Vector { elem: 4, len: 64 },
        AirType::Vector { elem: 2, len: 2 },
        AirType::Function {
            ret: 0,
            params: vec![5, 5, 5, 5, 6, 2],
            vararg: false,
        },
        AirType::Function {
            ret: 1,
            params: vec![2],
            vararg: false,
        },
        AirType::Function {
            ret: 7,
            params: vec![5, 3, 8, 1],
            vararg: false,
        },
        AirType::Function {
            ret: 7,
            params: vec![7, 7, 7],
            vararg: false,
        },
        AirType::Function {
            ret: 0,
            params: vec![7, 5, 3, 8, 1],
            vararg: false,
        },
    ];

    // Module values (0..13):
    // 0: kernel fn mma_8x8_test
    // 1: air.is_uniform.i32
    // 2: air.simdgroup_matrix_8x8_load.v64f32.p1f32
    // 3: air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32
    // 4: air.simdgroup_matrix_8x8_store.v64f32.p1f32
    // 5: i64(8)  (stride = 8)
    // 6: <2 x i32>(0, 0) (origin = (0, 0))
    // 7: i1(0)   (false)
    // 8: i1(1)   (true)
    // 9: i32(64) (tile elem count)
    // 10: i32(0)
    // 11: i32(1)
    // 12: i32(2)
    // 13: i32(3)
    // 14: i32(4)
    // 15: i32(5)
    let module_values = vec![
        AirValue { ty: 9, kind: AirValueKind::Function(0) },
        AirValue { ty: 10, kind: AirValueKind::Function(1) },
        AirValue { ty: 11, kind: AirValueKind::Function(2) },
        AirValue { ty: 12, kind: AirValueKind::Function(3) },
        AirValue { ty: 13, kind: AirValueKind::Function(4) },
        AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(8)) },
        AirValue { ty: 8, kind: AirValueKind::Const(AirConst::Null) },
        AirValue { ty: 1, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: 1, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: 2, kind: AirValueKind::Const(AirConst::Int(64)) },
        AirValue { ty: 2, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: 2, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: 2, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: 2, kind: AirValueKind::Const(AirConst::Int(3)) },
        AirValue { ty: 2, kind: AirValueKind::Const(AirConst::Int(4)) },
        AirValue { ty: 2, kind: AirValueKind::Const(AirConst::Int(5)) },
    ];
    let mv_len = module_values.len();

    // Args: mv_len + 0..6
    let arg_a = mv_len;
    let arg_b = mv_len + 1;
    let arg_c = mv_len + 2;
    let arg_d = mv_len + 3;
    let arg_flag = mv_len + 4;
    let arg_sg_id = mv_len + 5;

    // Local instruction ValueIds: mv_len + 6..
    let v_tile_off = mv_len + 6;
    let v_pa = mv_len + 7;
    let v_pb = mv_len + 8;
    let v_pc = mv_len + 9;
    let v_pd = mv_len + 10;
    let v_is_u = mv_len + 11;
    let v_is_u32 = mv_len + 12;
    let v_ma = mv_len + 13;
    let v_mb = mv_len + 14;
    let v_mc = mv_len + 15;
    let v_md = mv_len + 16;

    let mut local_values = Vec::new();
    for (i, &ty) in [5, 5, 5, 5, 6, 2].iter().enumerate() {
        local_values.push(AirValue {
            ty,
            kind: AirValueKind::Arg(i),
        });
    }
    for &ty in &[2, 5, 5, 5, 5, 1, 2, 7, 7, 7, 7] {
        local_values.push(AirValue {
            ty,
            kind: AirValueKind::Inst,
        });
    }

    let b_trans_val = if transpose_b { 8 } else { 7 };
    let block0 = AirBasicBlock {
        insts: vec![
            // tile_off = sg_id * 64
            AirInst::BinOp {
                result: v_tile_off,
                ty: 2,
                op: BinOp::Mul,
                lhs: arg_sg_id,
                rhs: 9,
            },
            AirInst::Gep {
                result: v_pa,
                ty: 5,
                source_elem_ty: Some(4),
                base: arg_a,
                indices: vec![v_tile_off],
            },
            AirInst::Gep {
                result: v_pb,
                ty: 5,
                source_elem_ty: Some(4),
                base: arg_b,
                indices: vec![v_tile_off],
            },
            AirInst::Gep {
                result: v_pc,
                ty: 5,
                source_elem_ty: Some(4),
                base: arg_c,
                indices: vec![v_tile_off],
            },
            AirInst::Gep {
                result: v_pd,
                ty: 5,
                source_elem_ty: Some(4),
                base: arg_d,
                indices: vec![v_tile_off],
            },
            // Test air.is_uniform.i32 -> store 1 into flag[0]
            AirInst::Call {
                result: Some(v_is_u),
                ty: 1,
                callee: 1,
                args: vec![arg_sg_id],
            },
            AirInst::Cast {
                result: v_is_u32,
                ty: 2,
                op: CastOp::ZExt,
                operand: v_is_u,
            },
            AirInst::Store {
                ptr: arg_flag,
                val: v_is_u32,
                align: 4,
            },
            // Load A, B (possibly transposed), C -> MMA -> Store D
            AirInst::Call {
                result: Some(v_ma),
                ty: 7,
                callee: 2,
                args: vec![v_pa, 5, 6, 7],
            },
            AirInst::Call {
                result: Some(v_mb),
                ty: 7,
                callee: 2,
                args: vec![v_pb, 5, 6, b_trans_val],
            },
            AirInst::Call {
                result: Some(v_mc),
                ty: 7,
                callee: 2,
                args: vec![v_pc, 5, 6, 7],
            },
            AirInst::Call {
                result: Some(v_md),
                ty: 7,
                callee: 3,
                args: vec![v_ma, v_mb, v_mc],
            },
            AirInst::Call {
                result: None,
                ty: 0,
                callee: 4,
                args: vec![v_md, v_pd, 5, 6, 7],
            },
            AirInst::Ret { val: None },
        ],
    };

    let functions = vec![
        AirFunction {
            name: "mma_8x8_test".to_string(),
            value_id: 0,
            func_ty: 9,
            ret_ty: 0,
            param_tys: vec![5, 5, 5, 5, 6, 2],
            is_proto: false,
            section: String::new(),
            blocks: vec![block0],
            local_values,
            arg_value_base: mv_len,
            strtab_range: None,
        },
        AirFunction {
            name: "air.is_uniform.i32".to_string(),
            value_id: 1,
            func_ty: 10,
            ret_ty: 1,
            param_tys: vec![2],
            is_proto: true,
            section: String::new(),
            blocks: Vec::new(),
            local_values: Vec::new(),
            arg_value_base: mv_len,
            strtab_range: None,
        },
        AirFunction {
            name: "air.simdgroup_matrix_8x8_load.v64f32.p1f32".to_string(),
            value_id: 2,
            func_ty: 11,
            ret_ty: 7,
            param_tys: vec![5, 3, 8, 1],
            is_proto: true,
            section: String::new(),
            blocks: Vec::new(),
            local_values: Vec::new(),
            arg_value_base: mv_len,
            strtab_range: None,
        },
        AirFunction {
            name: "air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32"
                .to_string(),
            value_id: 3,
            func_ty: 12,
            ret_ty: 7,
            param_tys: vec![7, 7, 7],
            is_proto: true,
            section: String::new(),
            blocks: Vec::new(),
            local_values: Vec::new(),
            arg_value_base: mv_len,
            strtab_range: None,
        },
        AirFunction {
            name: "air.simdgroup_matrix_8x8_store.v64f32.p1f32".to_string(),
            value_id: 4,
            func_ty: 13,
            ret_ty: 0,
            param_tys: vec![7, 5, 3, 8, 1],
            is_proto: true,
            section: String::new(),
            blocks: Vec::new(),
            local_values: Vec::new(),
            arg_value_base: mv_len,
            strtab_range: None,
        },
    ];

    // Build !air.kernel metadata describing the 5 buffers + simdgroup_index_in_threadgroup builtin.
    let mut metadata: Vec<AirMd> = Vec::new();
    let mut add_md = |m: AirMd| -> MdId {
        let id = metadata.len();
        metadata.push(m);
        id
    };
    let s_buf = add_md(AirMd::String("air.buffer".to_string()));
    let s_loc = add_md(AirMd::String("air.location_index".to_string()));
    let s_rd = add_md(AirMd::String("air.read".to_string()));
    let s_rw = add_md(AirMd::String("air.read_write".to_string()));
    let s_as = add_md(AirMd::String("air.address_space".to_string()));
    let s_sg = add_md(AirMd::String(
        "air.simdgroup_index_in_threadgroup".to_string(),
    ));
    let v0 = add_md(AirMd::Value { ty: 2, val: 10 });
    let v1 = add_md(AirMd::Value { ty: 2, val: 11 });
    let v2 = add_md(AirMd::Value { ty: 2, val: 12 });
    let v3 = add_md(AirMd::Value { ty: 2, val: 13 });
    let v4 = add_md(AirMd::Value { ty: 2, val: 14 });
    let v5 = add_md(AirMd::Value { ty: 2, val: 15 });
    let v_fn = add_md(AirMd::Value { ty: 9, val: 0 });
    let empty_node = add_md(AirMd::Node(vec![]));

    let arg0 = add_md(AirMd::Node(vec![
        Some(v0),
        Some(s_buf),
        Some(s_loc),
        Some(v0),
        Some(s_rd),
        Some(s_as),
        Some(v1),
    ]));
    let arg1 = add_md(AirMd::Node(vec![
        Some(v1),
        Some(s_buf),
        Some(s_loc),
        Some(v1),
        Some(s_rd),
        Some(s_as),
        Some(v1),
    ]));
    let arg2 = add_md(AirMd::Node(vec![
        Some(v2),
        Some(s_buf),
        Some(s_loc),
        Some(v2),
        Some(s_rd),
        Some(s_as),
        Some(v1),
    ]));
    let arg3 = add_md(AirMd::Node(vec![
        Some(v3),
        Some(s_buf),
        Some(s_loc),
        Some(v3),
        Some(s_rw),
        Some(s_as),
        Some(v1),
    ]));
    let arg4 = add_md(AirMd::Node(vec![
        Some(v4),
        Some(s_buf),
        Some(s_loc),
        Some(v4),
        Some(s_rw),
        Some(s_as),
        Some(v1),
    ]));
    let arg5 = add_md(AirMd::Node(vec![Some(v5), Some(s_sg)]));
    let args_list = add_md(AirMd::Node(vec![
        Some(arg0),
        Some(arg1),
        Some(arg2),
        Some(arg3),
        Some(arg4),
        Some(arg5),
    ]));
    let kernel_md = add_md(AirMd::Node(vec![
        Some(v_fn),
        Some(empty_node),
        Some(args_list),
    ]));

    let mut named_metadata = BTreeMap::new();
    named_metadata.insert("air.kernel".to_string(), vec![kernel_md]);

    AirModule {
        types,
        globals: Vec::new(),
        functions,
        module_values,
        metadata,
        named_metadata,
        sections: Vec::new(),
        target_triple: "air64-apple-macosx14.0.0".to_string(),
        data_layout: String::new(),
    }
}

#[test]
fn three_tier_simdgroup_matrix_8x8_and_is_uniform_numerical_e2e() {
    for transpose_b in [false, true] {
        let air = build_synthetic_mma_8x8_air_module(transpose_b);

        // Two independent 8x8 tiles executed concurrently across 2 simdgroups ([32, 2, 1]).
        let num_tiles = 2usize;
        let elems = num_tiles * 64;
        let a: Vec<f32> = (0..elems)
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.25)
            .collect();
        let b: Vec<f32> = (0..elems)
            .map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * 0.25)
            .collect();
        let c: Vec<f32> = (0..elems)
            .map(|i| (((i * 5 + 1) % 13) as f32 - 6.0) * 0.5)
            .collect();
        let mut expected = vec![0.0f32; elems];
        for t in 0..num_tiles {
            let base = t * 64;
            for r in 0..8 {
                for col in 0..8 {
                    let mut acc = c[base + r * 8 + col];
                    for k in 0..8 {
                        let bv = if transpose_b {
                            b[base + col * 8 + k]
                        } else {
                            b[base + k * 8 + col]
                        };
                        acc = a[base + r * 8 + k].mul_add(bv, acc);
                    }
                    expected[base + r * 8 + col] = acc;
                }
            }
        }

        // Tier 0 (SubgroupMatrix): verify Dawn chromium_experimental_subgroup_matrix WGSL emission.
        {
            let opts = CompileOptions {
                workgroup_size: [32, 2, 1],
                matrix_tier: SubgroupMatrixTier::SubgroupMatrix,
                ..Default::default()
            };
            let lowered = air2_naga::lower_kernel(&air, "mma_8x8_test", &opts)
                .expect("Tier 0 lowering failed");
            assert!(lowered.uses_subgroup_matrix);
            assert_eq!(lowered.workgroup_size, [64, 1, 1]);
            let wgsl = to_wgsl(&lowered).expect("Tier 0 WGSL emit failed");
            assert!(wgsl.contains("enable chromium_experimental_subgroup_matrix;"));
            assert!(wgsl.contains("subgroup_matrix_left<f32, 8, 8>"));
            assert!(wgsl.contains("subgroup_matrix_right<f32, 8, 8>"));
            assert!(wgsl.contains("subgroup_matrix_result<f32, 8, 8>"));
            assert!(wgsl.contains("subgroupMatrixLoad<"));
            assert!(wgsl.contains("subgroupMatrixMultiplyAccumulate("));
            assert!(wgsl.contains("subgroupMatrixStore("));
            assert!(
                !wgsl.contains("coopLoad")
                    && !wgsl.contains("coopStore")
                    && !wgsl.contains("coopMultiplyAdd"),
                "Tier 0 WGSL had unrewritten coop tokens:\n{wgsl}"
            );
            println!(
                "[Tier 0 PASS] simdgroup_matrix_8x8(transpose_b={transpose_b}): {} bytes Dawn WGSL",
                wgsl.len()
            );
        }

        // Tier 1 (Subgroups): zero shared mem, register-tiled subgroupShuffle + fma, real GPU E2E.
        {
            let opts = CompileOptions {
                workgroup_size: [32, 2, 1],
                matrix_tier: SubgroupMatrixTier::Subgroups,
                ..Default::default()
            };
            let lowered = air2_naga::lower_kernel(&air, "mma_8x8_test", &opts)
                .expect("Tier 1 lowering failed");
            assert!(lowered.uses_subgroups);
            assert!(!lowered.uses_subgroup_matrix);
            assert_eq!(lowered.workgroup_size, [64, 1, 1]);
            let wgsl = to_wgsl(&lowered).expect("Tier 1 WGSL emit failed");
            assert!(wgsl.contains("enable subgroups;"));
            assert!(wgsl.contains("subgroupShuffle("));
            assert!(
                !wgsl.contains("var<workgroup>"),
                "Tier 1 Subgroups must use ZERO extra workgroup memory:\n{wgsl}"
            );

            #[cfg(not(target_arch = "wasm32"))]
            if let Some(gpu) = WgpuHarness::try_new_with_subgroups(true) {
                let d_init = vec![0.0f32; elems];
                let flag_init = vec![0u32; 4];
                let res = gpu.run_compute(
                    &wgsl,
                    &lowered.entry_point,
                    &[
                        (0, &f32_slice_to_bytes(&a), false),
                        (1, &f32_slice_to_bytes(&b), false),
                        (2, &f32_slice_to_bytes(&c), false),
                        (3, &f32_slice_to_bytes(&d_init), true),
                        (4, &u32_slice_to_bytes(&flag_init), true),
                    ],
                    [1, 1, 1],
                );
                let got_d = bytes_to_f32_vec(&res[&3]);
                let got_flag = bytes_to_u32_vec(&res[&4]);
                assert_eq!(got_flag[0], 1, "air.is_uniform should evaluate to true");
                let mut max_err = 0.0f32;
                for i in 0..elems {
                    let err = (got_d[i] - expected[i]).abs();
                    max_err = max_err.max(err);
                    assert!(
                        err < 1e-5,
                        "Tier 1 MMA(transpose_b={transpose_b}) mismatch at {i}: got {} expected {}",
                        got_d[i],
                        expected[i]
                    );
                }
                println!(
                    "[WebGPU Tier 1 PASS] simdgroup_matrix_8x8(transpose_b={transpose_b}, 2 tiles): max_err={max_err:.2e} flag={}",
                    got_flag[0]
                );
            }
        }

        // Tier 2 (Baseline): zero extensions, compact stride-9 scratchpad, real GPU E2E.
        {
            let opts = CompileOptions {
                workgroup_size: [32, 2, 1],
                matrix_tier: SubgroupMatrixTier::Baseline,
                ..Default::default()
            };
            let lowered = air2_naga::lower_kernel(&air, "mma_8x8_test", &opts)
                .expect("Tier 2 lowering failed");
            assert!(!lowered.uses_subgroups);
            assert!(!lowered.uses_subgroup_matrix);
            let wgsl = to_wgsl(&lowered).expect("Tier 2 WGSL emit failed");
            assert!(
                !wgsl.contains("enable subgroups"),
                "Tier 2 Baseline must not emit enable subgroups:\n{wgsl}"
            );
            assert!(wgsl.contains("_air2_mma_scratch: array<f32, 144>"));

            #[cfg(not(target_arch = "wasm32"))]
            if let Some(gpu) = WgpuHarness::try_new_with_subgroups(false) {
                let d_init = vec![0.0f32; elems];
                let flag_init = vec![0u32; 4];
                let res = gpu.run_compute(
                    &wgsl,
                    &lowered.entry_point,
                    &[
                        (0, &f32_slice_to_bytes(&a), false),
                        (1, &f32_slice_to_bytes(&b), false),
                        (2, &f32_slice_to_bytes(&c), false),
                        (3, &f32_slice_to_bytes(&d_init), true),
                        (4, &u32_slice_to_bytes(&flag_init), true),
                    ],
                    [1, 1, 1],
                );
                let got_d = bytes_to_f32_vec(&res[&3]);
                let got_flag = bytes_to_u32_vec(&res[&4]);
                assert_eq!(got_flag[0], 1, "air.is_uniform should evaluate to true");
                let mut max_err = 0.0f32;
                for i in 0..elems {
                    let err = (got_d[i] - expected[i]).abs();
                    max_err = max_err.max(err);
                    assert!(
                        err < 1e-5,
                        "Tier 2 MMA(transpose_b={transpose_b}) mismatch at {i}: got {} expected {}",
                        got_d[i],
                        expected[i]
                    );
                }
                println!(
                    "[WebGPU Tier 2 PASS] simdgroup_matrix_8x8(transpose_b={transpose_b}, 2 tiles, zero extensions): max_err={max_err:.2e}"
                );
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn real_mlx_metallib_gpu_numerical_e2e() {
    let path = std::env::var("AIR2_TEST_METALLIB").unwrap_or_else(|_| {
        "/tmp/emlx-audit/emlx-run/emlx/_build/test/lib/emlx/priv/mlx/lib/mlx.metallib".to_string()
    });
    let Ok(mlx_bytes) = std::fs::read(&path) else {
        eprintln!("[air2-naga] skipping real MLX GPU test: {path} not found");
        return;
    };
    let Some(gpu_base) = WgpuHarness::try_new_with_subgroups(false) else {
        return;
    };
    let gpu_sg = WgpuHarness::try_new_with_subgroups(true);

    // 1. Real MLX vv_Addfloat32 (1024 floats, bit-exact)
    {
        let n = 1024usize;
        let a: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 - 120.0).collect();
        let b: Vec<f32> = (0..n).map(|i| (i as f32) * -0.25 + 42.0).collect();
        let out_init = vec![0.0f32; n];
        let opts = CompileOptions {
            workgroup_size: [64, 1, 1],
            ..Default::default()
        };
        let lowered =
            compile_metallib_kernel_to_naga(&mlx_bytes, "vv_Addfloat32", &opts).unwrap();
        let wgsl = to_wgsl(&lowered).unwrap();
        let res = gpu_base.run_compute(
            &wgsl,
            &lowered.entry_point,
            &[
                (0, &f32_slice_to_bytes(&a), false),
                (1, &f32_slice_to_bytes(&b), false),
                (2, &f32_slice_to_bytes(&out_init), true),
            ],
            [(n as u32).div_ceil(64), 1, 1],
        );
        let got = bytes_to_f32_vec(&res[&2]);
        for i in 0..n {
            assert_eq!(got[i], a[i] + b[i], "MLX vv_Addfloat32 mismatch at {i}");
        }
        println!("[WebGPU MLX PASS] vv_Addfloat32 ({n} elems): bit-exact");
    }

    // 2. Real MLX v_Sinbfloat16bfloat16 (256 concurrent bf16 elements via RNE + atomic CAS)
    {
        let n = 256usize;
        let mut in_bytes = Vec::with_capacity(n * 2);
        let mut expected_f32 = Vec::with_capacity(n);
        for i in 0..n {
            let x = (i as f32) * 0.05 - 6.0;
            let bf_u16 = ((x.to_bits() + 0x7FFF + ((x.to_bits() >> 16) & 1)) >> 16) as u16;
            in_bytes.extend_from_slice(&bf_u16.to_le_bytes());
            let x_bf = f32::from_bits(u32::from(bf_u16) << 16);
            let y = x_bf.sin();
            let y_bf = ((y.to_bits() + 0x7FFF + ((y.to_bits() >> 16) & 1)) >> 16) as u16;
            expected_f32.push(f32::from_bits(u32::from(y_bf) << 16));
        }
        let out_bytes = vec![0u8; n * 2];
        let opts = CompileOptions {
            workgroup_size: [64, 1, 1],
            ..Default::default()
        };
        let lowered =
            compile_metallib_kernel_to_naga(&mlx_bytes, "v_Sinbfloat16bfloat16", &opts).unwrap();
        let wgsl = to_wgsl(&lowered).unwrap();
        let res = gpu_base.run_compute(
            &wgsl,
            &lowered.entry_point,
            &[(0, &in_bytes, false), (1, &out_bytes, true)],
            [(n as u32).div_ceil(64), 1, 1],
        );
        let got_raw = &res[&1];
        let mut max_err = 0.0f32;
        for i in 0..n {
            let bits = u16::from_le_bytes([got_raw[i * 2], got_raw[i * 2 + 1]]);
            let got = f32::from_bits(u32::from(bits) << 16);
            let err = (got - expected_f32[i]).abs();
            max_err = max_err.max(err);
            assert!(
                err < 2e-2,
                "MLX v_Sinbfloat16bfloat16 mismatch at {i}: got {got} expected {}",
                expected_f32[i]
            );
        }
        println!("[WebGPU MLX PASS] v_Sinbfloat16bfloat16 ({n} elems): max_err={max_err:.2e}");
    }

    // 3. Real MLX block_softmax_float32 (4 rows x 128 cols, subgroupMax + subgroupAdd)
    if let Some(ref gpu) = gpu_sg {
        let rows = 4usize;
        let cols = 128usize;
        let inp: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 13 + 7) % 29) as f32 - 14.0) * 0.25)
            .collect();
        let out_init = vec![0.0f32; rows * cols];
        let opts = CompileOptions {
            workgroup_size: [64, 1, 1],
            matrix_tier: SubgroupMatrixTier::Subgroups,
            ..Default::default()
        };
        let lowered =
            compile_metallib_kernel_to_naga(&mlx_bytes, "block_softmax_float32", &opts).unwrap();
        let wgsl = to_wgsl(&lowered).unwrap();
        let res = gpu.run_compute(
            &wgsl,
            &lowered.entry_point,
            &[
                (0, &f32_slice_to_bytes(&inp), false),
                (1, &f32_slice_to_bytes(&out_init), true),
                (2, &u32_slice_to_bytes(&[cols as u32]), false),
            ],
            [rows as u32, 1, 1],
        );
        let got = bytes_to_f32_vec(&res[&1]);
        let mut max_err = 0.0f32;
        for r in 0..rows {
            let row = &inp[r * cols..(r + 1) * cols];
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|&v| (v - m).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for c in 0..cols {
                let exp = exps[c] / sum;
                let err = (got[r * cols + c] - exp).abs();
                max_err = max_err.max(err);
                assert!(
                    err < 1e-5,
                    "MLX block_softmax_float32 mismatch at ({r},{c}): got {} expected {exp}",
                    got[r * cols + c]
                );
            }
        }
        println!("[WebGPU MLX PASS] block_softmax_float32 ({rows}x{cols}): max_err={max_err:.2e}");
    }

    // 4. Real MLX gemv_float32 (32 x 1280, exercises air.is_uniform + subgroup reduction)
    if let Some(ref gpu) = gpu_sg {
        let m = 32usize;
        let k = 1280usize;
        let mat: Vec<f32> = (0..m * k)
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.05)
            .collect();
        let x: Vec<f32> = (0..k)
            .map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * 0.05)
            .collect();
        let y_init = vec![0.0f32; m];
        let opts = CompileOptions {
            workgroup_size: [256, 1, 1],
            matrix_tier: SubgroupMatrixTier::Subgroups,
            ..Default::default()
        };
        let lowered = compile_metallib_kernel_to_naga(
            &mlx_bytes,
            "gemv_float32_bm1_bn8_sm1_sn32_tm4_tn4_nc0_axpby0",
            &opts,
        )
        .unwrap();
        let wgsl = to_wgsl(&lowered).unwrap();
        let res = gpu.run_compute(
            &wgsl,
            &lowered.entry_point,
            &[
                (0, &f32_slice_to_bytes(&mat), false),
                (1, &f32_slice_to_bytes(&x), false),
                (3, &f32_slice_to_bytes(&y_init), true),
                (4, &u32_slice_to_bytes(&[k as u32]), false),
                (5, &u32_slice_to_bytes(&[m as u32]), false),
                (6, &u32_slice_to_bytes(&[k as u32]), false),
                (11, &u32_slice_to_bytes(&[0u32, 0u32]), false),
                (12, &u32_slice_to_bytes(&[0u32, 0u32]), false),
            ],
            [(m as u32).div_ceil(4), 1, 1],
        );
        let got = bytes_to_f32_vec(&res[&3]);
        let mut max_err = 0.0f32;
        for r in 0..m {
            let mut acc = 0.0f32;
            for c in 0..k {
                acc = mat[r * k + c].mul_add(x[c], acc);
            }
            let err = (got[r] - acc).abs();
            max_err = max_err.max(err);
            assert!(
                err < 1e-3,
                "MLX gemv mismatch at row {r}: got {} expected {acc}",
                got[r]
            );
        }
        println!("[WebGPU MLX PASS] gemv_float32 ({m}x{k}): max_err={max_err:.2e}");
    }

    // 5. Real MLX steel_gemm_fused_nn_float32_float32_bm32_bn32_bk16_wm2_wn2
    //    Executed in BOTH Tier 1 (Subgroups) AND Tier 2 (Baseline, zero extensions),
    //    for BOTH aligned (64x64x64) AND unaligned (37x41x29) GEMM shapes!
    for &(m, n, k, aligned) in &[(64usize, 64usize, 64usize, true), (37, 41, 29, false)] {
        let a: Vec<f32> = (0..m * k)
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.25)
            .collect();
        let b: Vec<f32> = (0..k * n)
            .map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * 0.25)
            .collect();
        let mut expected = vec![0.0f32; m * n];
        for r in 0..m {
            for col in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc = a[r * k + kk].mul_add(b[kk * n + col], acc);
                }
                expected[r * n + col] = acc;
            }
        }

        let tiles_n = (n as u32).div_ceil(32);
        let tiles_m = (m as u32).div_ceil(32);
        let k_iters_aligned = (k as u32) / 16;
        // mlx::steel::GEMMParams (C layout, 72 bytes = 18 u32 words)
        let params_words: [u32; 18] = [
            m as u32,        // M
            n as u32,        // N
            k as u32,        // K
            k as u32,        // lda
            n as u32,        // ldb
            n as u32,        // ldd
            tiles_n,         // tiles_n
            tiles_m,         // tiles_m
            0, 0,            // batch_stride_a (i64)
            0, 0,            // batch_stride_b (i64)
            0, 0,            // batch_stride_d (i64)
            0,               // swizzle_log
            k_iters_aligned, // gemm_k_iterations_aligned
            0,               // batch_ndim
            0,               // tail padding
        ];
        let mut fcs = BTreeMap::new();
        fcs.insert(10, FunctionConstantValue::Bool(false)); // has_batch
        fcs.insert(100, FunctionConstantValue::Bool(false)); // use_out_source
        fcs.insert(110, FunctionConstantValue::Bool(false)); // do_axpby
        fcs.insert(200, FunctionConstantValue::Bool(aligned)); // align_M
        fcs.insert(201, FunctionConstantValue::Bool(aligned)); // align_N
        fcs.insert(202, FunctionConstantValue::Bool(aligned)); // align_K

        for (tier, harness_opt) in [
            (SubgroupMatrixTier::Subgroups, gpu_sg.as_ref()),
            (SubgroupMatrixTier::Baseline, Some(&gpu_base)),
        ] {
            let Some(gpu) = harness_opt else { continue };
            let opts = CompileOptions {
                workgroup_size: [32, 2, 2],
                function_constants: fcs.clone(),
                matrix_tier: tier,
                ..Default::default()
            };
            let lowered = compile_metallib_kernel_to_naga(
                &mlx_bytes,
                "steel_gemm_fused_nn_float32_float32_bm32_bn32_bk16_wm2_wn2",
                &opts,
            )
            .unwrap();
            let wgsl = to_wgsl(&lowered).unwrap();
            let d_init = vec![0.0f32; m * n];
            let res = gpu.run_compute(
                &wgsl,
                &lowered.entry_point,
                &[
                    (0, &f32_slice_to_bytes(&a), false),
                    (1, &f32_slice_to_bytes(&b), false),
                    (3, &f32_slice_to_bytes(&d_init), true),
                    (4, &u32_slice_to_bytes(&params_words), false),
                ],
                [tiles_n, tiles_m, 1],
            );
            let got = bytes_to_f32_vec(&res[&3]);
            let mut max_err = 0.0f32;
            for i in 0..m * n {
                let err = (got[i] - expected[i]).abs();
                max_err = max_err.max(err);
                assert!(
                    err < 1e-4,
                    "MLX steel_gemm tier={} ({m}x{n}x{k}) mismatch at {i}: got {} expected {}",
                    tier.as_str(),
                    got[i],
                    expected[i]
                );
            }
            println!(
                "[WebGPU MLX PASS] steel_gemm tier={:9} ({m}x{n}x{k}, aligned={aligned}): max_err={max_err:.2e}",
                tier.as_str()
            );
        }
    }
}
