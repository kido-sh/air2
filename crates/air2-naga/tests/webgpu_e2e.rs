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
    CompileOptions, FunctionConstantValue, MetallibArchive,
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
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("air2-naga-test"),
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
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(entry_point),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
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
    let mut err_buckets: BTreeMap<String, usize> = BTreeMap::new();
    let opts = CompileOptions {
        workgroup_size: [64, 1, 1],
        ..Default::default()
    };

    for mf in &compute {
        match air2_naga::unwrap_bitcode_slice(mf.bitcode)
            .and_then(air2_core::bitcode::parse_bitcode)
        {
            Ok(air) => {
                bitcode_ok += 1;
                match air2_naga::lower_kernel(&air, mf.name, &opts) {
                    Ok(lowered) => {
                        lowered_ok += 1;
                        match to_wgsl(&lowered) {
                            Ok(_) => wgsl_ok += 1,
                            Err(e) => {
                                *err_buckets
                                    .entry(format!("wgsl: {}", summarize_err(&e.to_string())))
                                    .or_default() += 1;
                            }
                        }
                    }
                    Err(e) => {
                        *err_buckets
                            .entry(summarize_err(&e.to_string()))
                            .or_default() += 1;
                    }
                }
            }
            Err(e) => {
                *err_buckets
                    .entry(summarize_err(&e.to_string()))
                    .or_default() += 1;
            }
        }
    }

    println!(
        "[external metallib] total_compute={} bitcode_parsed={} naga_validated={} wgsl_emitted={}",
        compute.len(),
        bitcode_ok,
        lowered_ok,
        wgsl_ok
    );
    let mut ranked: Vec<_> = err_buckets.into_iter().collect();
    ranked.sort_by_key(|a| std::cmp::Reverse(a.1));
    for (msg, cnt) in ranked.iter().take(20) {
        println!("  [{cnt:4}] {msg}");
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
