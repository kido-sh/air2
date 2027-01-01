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

/// Reentrant per-process lock serializing `wgpu::Instance` init/execution/teardown
/// across test threads so Mesa llvmpipe / Vulkan drivers do not race on global
/// LLVM or shader-cache state while still allowing one test to hold both a
/// baseline and a subgroup device concurrently.
#[cfg(not(target_arch = "wasm32"))]
struct GpuTestGuard;

#[cfg(not(target_arch = "wasm32"))]
static WGPU_LOCK_STATE: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)> =
    std::sync::Mutex::new((None, 0));
#[cfg(not(target_arch = "wasm32"))]
static WGPU_LOCK_CV: std::sync::Condvar = std::sync::Condvar::new();

#[cfg(not(target_arch = "wasm32"))]
impl GpuTestGuard {
    fn acquire() -> Self {
        let me = std::thread::current().id();
        let mut st = WGPU_LOCK_STATE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while matches!(st.0, Some(owner) if owner != me) {
            st = WGPU_LOCK_CV
                .wait(st)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        st.0 = Some(me);
        st.1 += 1;
        Self
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for GpuTestGuard {
    fn drop(&mut self) {
        let mut st = WGPU_LOCK_STATE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        st.1 = st.1.saturating_sub(1);
        if st.1 == 0 {
            st.0 = None;
            WGPU_LOCK_CV.notify_one();
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct WgpuHarness {
    device: wgpu::Device,
    queue: wgpu::Queue,
    _guard: GpuTestGuard,
}

#[cfg(not(target_arch = "wasm32"))]
impl WgpuHarness {
    fn try_new() -> Option<Self> {
        Self::try_new_with_subgroups(false)
    }

    fn try_new_with_subgroups(require_subgroups: bool) -> Option<Self> {
        let guard = GpuTestGuard::acquire();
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
        Some(Self {
            device,
            queue,
            _guard: guard,
        })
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
        let mut spv_opts = naga::back::spv::Options {
            lang_version: (1, 5),
            zero_initialize_workgroup_memory:
                naga::back::spv::ZeroInitializeWorkgroupMemoryMode::None,
            force_loop_bounding: false,
            ..Default::default()
        };
        spv_opts
            .flags
            .remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
        let spv = naga::back::spv::write_vec(
            &spv_mod,
            &spv_info,
            &spv_opts,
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
            let expected = air2_naga::spv_patch::strip_non_explicit_array_strides(&spv)
                .expect("strip_non_explicit_array_strides");
            assert_eq!(expected, spv2);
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
            wgsl.contains("atomicAnd")
                && wgsl.contains("atomicOr")
                && !wgsl.contains("atomicCompareExchangeWeak"),
            "expected wait-free atomicAnd+atomicOr sub-word store (Safari WebKit compatible) in WGSL:\n{wgsl}"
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
            "[WebGPU PASS] half_scale_add (256 concurrent f16 threads, wait-free atomicAnd+atomicOr): out[0]={sample0} out[255]={sample255}"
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
    type FamilyMatcher = (&'static str, fn(&str) -> bool);
    let families: &[FamilyMatcher] = &[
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

        // Subgroups mode: prefers fast 1-barrier ping-pong vec2<f32> workgroup scratchpad
        // when it fits within WebGPU's 16 KiB minimum budget, virtualizing `SubgroupId`
        // (`local_idx >> 5u`) so `<32`-lane GPUs (SIMD8/16) stay aligned with `_air2_mma_scratch`.
        {
            let opts = CompileOptions {
                workgroup_size: [32, 2, 1],
                matrix_tier: SubgroupMatrixTier::Subgroups,
                ..Default::default()
            };
            let lowered = air2_naga::lower_kernel(&air, "mma_8x8_test", &opts)
                .expect("Subgroups scratchpad lowering failed");
            assert!(!lowered.uses_subgroups);
            assert!(!lowered.uses_subgroup_matrix);
            assert_eq!(lowered.workgroup_size, [64, 1, 1]);
            let wgsl = to_wgsl(&lowered).expect("Subgroups scratchpad WGSL emit failed");
            assert!(
                !wgsl.contains("@builtin(subgroup_id)"),
                "scratchpad MMA must virtualize SubgroupId from local_invocation_index:\n{wgsl}"
            );
            assert!(wgsl.contains("_air2_mma_scratch: array<vec2<f32>, 288>"));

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
            assert!(wgsl.contains("_air2_mma_scratch: array<vec2<f32>, 288>"));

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

        // Subgroups tight-workgroup fallback: when 32 simdgroups exceed WebGPU's 16 KiB
        // fast-scratchpad budget, Subgroups mode automatically falls back to vectorized 12-vec2 subgroupShuffle
        // with zero extra workgroup memory.
        {
            let opts = CompileOptions {
                workgroup_size: [32, 32, 1],
                matrix_tier: SubgroupMatrixTier::Subgroups,
                ..Default::default()
            };
            let lowered = air2_naga::lower_kernel(&air, "mma_8x8_test", &opts)
                .expect("Subgroups shuffle-fallback lowering failed");
            assert!(lowered.uses_subgroups);
            let wgsl = to_wgsl(&lowered).expect("Subgroups shuffle-fallback WGSL emit failed");
            assert!(wgsl.contains("enable subgroups;"));
            assert!(wgsl.contains("subgroupShuffle("));
            assert!(
                !wgsl.contains("var<workgroup>"),
                "Subgroups shuffle fallback must use ZERO extra workgroup memory:\n{wgsl}"
            );
        }
    }
}

#[test]
fn dynamic_offset_memcpy_aligned_vs_unaligned_e2e() {
    use air2_core::air_ir::*;
    use std::collections::BTreeMap;

    // Build synthetic AIR kernel testing dynamic-offset `llvm.memcpy` into threadgroup memory:
    // - `aligned == true`: `float*` GEP at `tid * 4` (`len = 16` bytes = 4 floats) -> 0 atomics!
    // - `aligned == false`: `i8*` GEP at `tid * 8 + 1` (`len = 7` bytes) -> preserves atomic RMW!
    let build_memcpy_air = |aligned: bool| -> AirModule {
        // Types:
        // 0: void
        // 1: i1
        // 2: i8
        // 3: i32
        // 4: i64
        // 5: f32
        // 6: ptr addrspace(1) i8
        // 7: ptr addrspace(1) f32
        // 8: ptr addrspace(3) i8
        // 9: ptr addrspace(3) f32
        // 10: [256 x f32] (1024 bytes)
        // 11: ptr addrspace(3) [256 x f32]
        // 12: [512 x i8] (512 bytes)
        // 13: ptr addrspace(3) [512 x i8]
        // 14: fn void(ptr1, ptr1, i32)
        // 15: fn void(ptr3 i8, ptr1 i8, i64, i1)  (llvm.memcpy.p3i8.p1i8.i64)
        // 16: fn void(i32)                         (air.wg.barrier)
        let buf_ptr_ty = if aligned { 7 } else { 6 };
        let tg_arr_ty = if aligned { 10 } else { 12 };
        let tg_ptr_ty = if aligned { 11 } else { 13 };
        let types = vec![
            AirType::Void,
            AirType::Int(1),
            AirType::Int(8),
            AirType::Int(32),
            AirType::Int(64),
            AirType::Float,
            AirType::Pointer { pointee: Some(2), addr_space: 1 },
            AirType::Pointer { pointee: Some(5), addr_space: 1 },
            AirType::Pointer { pointee: Some(2), addr_space: 3 },
            AirType::Pointer { pointee: Some(5), addr_space: 3 },
            AirType::Array { elem: 5, len: 256 },
            AirType::Pointer { pointee: Some(10), addr_space: 3 },
            AirType::Array { elem: 2, len: 512 },
            AirType::Pointer { pointee: Some(12), addr_space: 3 },
            AirType::Function { ret: 0, params: vec![buf_ptr_ty, buf_ptr_ty, 3], vararg: false },
            AirType::Function { ret: 0, params: vec![8, 6, 4, 1], vararg: false },
            AirType::Function { ret: 0, params: vec![3], vararg: false },
        ];

        // Module values:
        // 0: fn memcpy_test
        // 1: fn llvm.memcpy.p3i8.p1i8.i64
        // 2: fn air.wg.barrier
        // 3: global tg_buf (addrspace 3)
        // 4..12: constants
        let module_values = vec![
            AirValue { ty: 14, kind: AirValueKind::Function(0) },
            AirValue { ty: 15, kind: AirValueKind::Function(1) },
            AirValue { ty: 16, kind: AirValueKind::Function(2) },
            AirValue { ty: tg_ptr_ty, kind: AirValueKind::Global(0) },
            AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(0)) },  // 4: i32 0
            AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(1)) },  // 5: i32 1
            AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(2)) },  // 6: i32 2
            AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(4)) },  // 7: i32 4
            AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(8)) },  // 8: i32 8
            AirValue { ty: 4, kind: AirValueKind::Const(AirConst::Int(16)) }, // 9: i64 16
            AirValue { ty: 4, kind: AirValueKind::Const(AirConst::Int(7)) },  // 10: i64 7
            AirValue { ty: 1, kind: AirValueKind::Const(AirConst::Int(0)) },  // 11: i1 false
            AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(3)) },  // 12: i32 3
        ];
        let mv_len = module_values.len();
        let arg_src = mv_len;
        let arg_dst = mv_len + 1;
        let arg_tid = mv_len + 2;

        let mut local_values = vec![
            AirValue { ty: buf_ptr_ty, kind: AirValueKind::Arg(0) },
            AirValue { ty: buf_ptr_ty, kind: AirValueKind::Arg(1) },
            AirValue { ty: 3, kind: AirValueKind::Arg(2) },
        ];
        let mut push_local = |ty: TypeId, kind: AirValueKind| -> ValueId {
            let id = mv_len + local_values.len();
            local_values.push(AirValue { ty, kind });
            id
        };

        let mut insts = Vec::new();
        if aligned {
            // base_idx = tid * 4
            let base_idx = push_local(3, AirValueKind::Inst);
            insts.push(AirInst::BinOp {
                result: base_idx, ty: 3, op: BinOp::Mul, lhs: arg_tid, rhs: 7,
            });
            let src_gep = push_local(7, AirValueKind::Inst);
            insts.push(AirInst::Gep {
                result: src_gep, ty: 7, source_elem_ty: Some(5), base: arg_src,
                indices: vec![base_idx],
            });
            let src_i8 = push_local(6, AirValueKind::Inst);
            insts.push(AirInst::Cast {
                result: src_i8, ty: 6, op: CastOp::BitCast, operand: src_gep,
            });
            let tg_gep = push_local(9, AirValueKind::Inst);
            insts.push(AirInst::Gep {
                result: tg_gep, ty: 9, source_elem_ty: Some(10), base: 3,
                indices: vec![4, base_idx],
            });
            let tg_i8 = push_local(8, AirValueKind::Inst);
            insts.push(AirInst::Cast {
                result: tg_i8, ty: 8, op: CastOp::BitCast, operand: tg_gep,
            });
            // Dynamic-offset 4B-aligned memcpy (16 bytes) from storage to workgroup.
            insts.push(AirInst::Call {
                result: None, ty: 0, callee: 1, args: vec![tg_i8, src_i8, 9, 11],
            });
            insts.push(AirInst::Call {
                result: None, ty: 0, callee: 2, args: vec![6],
            });
            // Read back 4 floats from workgroup and store to dst.
            for k in 0..4usize {
                let k_val = match k {
                    0 => 4,
                    1 => 5,
                    2 => 6,
                    _ => 12,
                };
                let tg_k = push_local(9, AirValueKind::Inst);
                insts.push(AirInst::Gep {
                    result: tg_k, ty: 9, source_elem_ty: Some(5), base: tg_gep,
                    indices: vec![k_val],
                });
                let v = push_local(5, AirValueKind::Inst);
                insts.push(AirInst::Load { result: v, ty: 5, ptr: tg_k, align: 4 });
                let dst_k = push_local(7, AirValueKind::Inst);
                insts.push(AirInst::Gep {
                    result: dst_k, ty: 7, source_elem_ty: Some(5), base: arg_dst,
                    indices: vec![base_idx],
                });
                let dst_ki = push_local(7, AirValueKind::Inst);
                insts.push(AirInst::Gep {
                    result: dst_ki, ty: 7, source_elem_ty: Some(5), base: dst_k,
                    indices: vec![k_val],
                });
                insts.push(AirInst::Store { ptr: dst_ki, val: v, align: 4 });
            }
        } else {
            // byte_off = tid * 8 + 1 (unaligned!)
            let t8 = push_local(3, AirValueKind::Inst);
            insts.push(AirInst::BinOp {
                result: t8, ty: 3, op: BinOp::Mul, lhs: arg_tid, rhs: 8,
            });
            let off1 = push_local(3, AirValueKind::Inst);
            insts.push(AirInst::BinOp {
                result: off1, ty: 3, op: BinOp::Add, lhs: t8, rhs: 5,
            });
            let src_p = push_local(6, AirValueKind::Inst);
            insts.push(AirInst::Gep {
                result: src_p, ty: 6, source_elem_ty: Some(2), base: arg_src,
                indices: vec![off1],
            });
            let tg_p = push_local(8, AirValueKind::Inst);
            insts.push(AirInst::Gep {
                result: tg_p, ty: 8, source_elem_ty: Some(12), base: 3,
                indices: vec![4, off1],
            });
            // Dynamic-offset unaligned memcpy (7 bytes) from storage to workgroup.
            insts.push(AirInst::Call {
                result: None, ty: 0, callee: 1, args: vec![tg_p, src_p, 10, 11],
            });
            insts.push(AirInst::Call {
                result: None, ty: 0, callee: 2, args: vec![6],
            });
            // Read back 7 bytes from workgroup and store to dst at same unaligned offset.
            let dst_p = push_local(6, AirValueKind::Inst);
            insts.push(AirInst::Gep {
                result: dst_p, ty: 6, source_elem_ty: Some(2), base: arg_dst,
                indices: vec![off1],
            });
            for k in 0..7u32 {
                let c_k = push_local(3, AirValueKind::Const(AirConst::Int(u64::from(k))));
                let tg_k = push_local(8, AirValueKind::Inst);
                insts.push(AirInst::Gep {
                    result: tg_k, ty: 8, source_elem_ty: Some(2), base: tg_p,
                    indices: vec![c_k],
                });
                let b = push_local(2, AirValueKind::Inst);
                insts.push(AirInst::Load { result: b, ty: 2, ptr: tg_k, align: 1 });
                let dst_k = push_local(6, AirValueKind::Inst);
                insts.push(AirInst::Gep {
                    result: dst_k, ty: 6, source_elem_ty: Some(2), base: dst_p,
                    indices: vec![c_k],
                });
                insts.push(AirInst::Store { ptr: dst_k, val: b, align: 1 });
            }
        }
        insts.push(AirInst::Ret { val: None });

        let globals = vec![AirGlobal {
            name: "tg_buf".to_string(),
            value_id: 3,
            value_ty: tg_arr_ty,
            ptr_ty: tg_ptr_ty,
            addr_space: 3,
            is_const: false,
            init_val: None,
            section: String::new(),
            strtab_range: None,
        }];
        let functions = vec![
            AirFunction {
                name: "memcpy_test".to_string(),
                value_id: 0,
                func_ty: 14,
                ret_ty: 0,
                param_tys: vec![buf_ptr_ty, buf_ptr_ty, 3],
                is_proto: false,
                section: String::new(),
                blocks: vec![AirBasicBlock { insts }],
                local_values,
                arg_value_base: mv_len,
                strtab_range: None,
            },
            AirFunction {
                name: "llvm.memcpy.p3i8.p1i8.i64".to_string(),
                value_id: 1,
                func_ty: 15,
                ret_ty: 0,
                param_tys: vec![8, 6, 4, 1],
                is_proto: true,
                section: String::new(),
                blocks: Vec::new(),
                local_values: Vec::new(),
                arg_value_base: mv_len,
                strtab_range: None,
            },
            AirFunction {
                name: "air.wg.barrier".to_string(),
                value_id: 2,
                func_ty: 16,
                ret_ty: 0,
                param_tys: vec![3],
                is_proto: true,
                section: String::new(),
                blocks: Vec::new(),
                local_values: Vec::new(),
                arg_value_base: mv_len,
                strtab_range: None,
            },
        ];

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
        let s_tid = add_md(AirMd::String("air.thread_index_in_threadgroup".to_string()));
        let v0 = add_md(AirMd::Value { ty: 3, val: 4 });
        let v1 = add_md(AirMd::Value { ty: 3, val: 5 });
        let v2 = add_md(AirMd::Value { ty: 3, val: 6 });
        let v_fn = add_md(AirMd::Value { ty: 14, val: 0 });
        let empty = add_md(AirMd::Node(vec![]));
        let a0 = add_md(AirMd::Node(vec![
            Some(v0), Some(s_buf), Some(s_loc), Some(v0), Some(s_rd), Some(s_as), Some(v1),
        ]));
        let a1 = add_md(AirMd::Node(vec![
            Some(v1), Some(s_buf), Some(s_loc), Some(v1), Some(s_rw), Some(s_as), Some(v1),
        ]));
        let a2 = add_md(AirMd::Node(vec![Some(v2), Some(s_tid)]));
        let arg_list = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
        let k_entry = add_md(AirMd::Node(vec![Some(v_fn), Some(empty), Some(arg_list)]));
        let mut named_metadata = BTreeMap::new();
        named_metadata.insert("air.kernel".to_string(), vec![k_entry]);

        AirModule {
            types,
            globals,
            functions,
            module_values,
            metadata,
            named_metadata,
            sections: Vec::new(),
            target_triple: "air64-apple-macosx14.0.0".to_string(),
            data_layout: String::new(),
        }
    };

    let opts = CompileOptions {
        workgroup_size: [64, 1, 1],
        matrix_tier: SubgroupMatrixTier::Baseline,
        ..Default::default()
    };

    // 1. Aligned dynamic-offset memcpy: ZERO atomics in WGSL + exact GPU output.
    {
        let air = build_memcpy_air(true);
        let lowered = air2_naga::lower_kernel(&air, "memcpy_test", &opts)
            .expect("aligned memcpy lower failed");
        let wgsl = to_wgsl(&lowered).expect("aligned memcpy WGSL failed");
        validate_pure_baseline_wgsl(&wgsl, "aligned_memcpy_test");
        assert!(
            !wgsl.contains("atomic"),
            "4B-aligned dynamic-offset llvm.memcpy must emit ZERO atomics:\n{wgsl}"
        );

        #[cfg(not(target_arch = "wasm32"))]
        if let Some(gpu) = WgpuHarness::try_new_with_subgroups(false) {
            let src: Vec<f32> = (0..256).map(|i| (i as f32) * 1.25 - 50.0).collect();
            let dst_init = vec![0.0f32; 256];
            let res = gpu.run_compute(
                &wgsl,
                &lowered.entry_point,
                &[
                    (0, &f32_slice_to_bytes(&src), false),
                    (1, &f32_slice_to_bytes(&dst_init), true),
                ],
                [1, 1, 1],
            );
            let got = bytes_to_f32_vec(&res[&1]);
            assert_eq!(got, src, "aligned dynamic-offset memcpy GPU mismatch");
            println!("[WebGPU PASS] aligned dynamic-offset llvm.memcpy: 0 atomics, bit-exact");
        }
    }

    // 2. Unaligned dynamic-offset memcpy: preserves atomicAnd/atomicOr (0 CAS) + exact byte copy.
    {
        let air = build_memcpy_air(false);
        let lowered = air2_naga::lower_kernel(&air, "memcpy_test", &opts)
            .expect("unaligned memcpy lower failed");
        let wgsl = to_wgsl(&lowered).expect("unaligned memcpy WGSL failed");
        validate_pure_baseline_wgsl(&wgsl, "unaligned_memcpy_test");
        assert!(
            wgsl.contains("atomicAnd") && wgsl.contains("atomicOr"),
            "unaligned dynamic-offset llvm.memcpy must preserve wait-free atomic sub-word stores:\n{wgsl}"
        );

        #[cfg(not(target_arch = "wasm32"))]
        if let Some(gpu) = WgpuHarness::try_new_with_subgroups(false) {
            let src: Vec<u8> = (0..512).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
            let dst_init = vec![0x55u8; 512];
            let res = gpu.run_compute(
                &wgsl,
                &lowered.entry_point,
                &[(0, &src, false), (1, &dst_init, true)],
                [1, 1, 1],
            );
            let got = &res[&1];
            for tid in 0..64usize {
                let base = tid * 8;
                assert_eq!(got[base], 0x55u8, "untouched byte at {base} corrupted");
                for k in 0..7usize {
                    assert_eq!(
                        got[base + 1 + k],
                        src[base + 1 + k],
                        "unaligned memcpy mismatch at tid={tid} k={k}"
                    );
                }
            }
            println!("[WebGPU PASS] unaligned dynamic-offset llvm.memcpy: race-free atomicAnd/Or, bit-exact");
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

fn validate_pure_baseline_wgsl(wgsl: &str, label: &str) {
    assert!(
        !wgsl.contains("enable subgroups"),
        "{label}: Baseline T2 WGSL must not emit `enable subgroups`:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("diagnostic(off, subgroup_uniformity)"),
        "{label}: Baseline T2 WGSL must not emit subgroup_uniformity diagnostic:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("atomicCompareExchangeWeak"),
        "{label}: WGSL must not emit atomicCompareExchangeWeak (Safari 27.2 WebKit MSL bug):\n{wgsl}"
    );
    let parsed = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|e| panic!("{label}: naga WGSL parse failed:\n{}", e.emit_to_string(wgsl)));
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    validator.validate(&parsed).unwrap_or_else(|e| {
        panic!(
            "{label}: naga Baseline validation failed:\n{}",
            e.emit_to_string(wgsl)
        )
    });
}

#[test]
fn baseline_t2_subgroup_emulation_and_predication_e2e() {
    use air2_core::air_ir::*;

    // Build a synthetic AIR kernel exercising Baseline T2 emulation for:
    // - air.simd_sum.f32 (uniform)
    // - air.simd_any.i1 + non-uniform `if (any_nan) { NaN } else { air.simd_max.f32 }`
    // - air.simd_shuffle_down.f32 inside non-uniform `if (sg_id == 0)`
    // - air.simd_prefix_inclusive_sum.f32 & air.simd_prefix_exclusive_sum.f32
    // - air.quad_sum.f32
    // - concurrent sub-word i8 store (must emit atomicAnd + atomicOr, never CAS)
    let types = vec![
        AirType::Void,                                                  // 0
        AirType::Int(1),                                                // 1: i1
        AirType::Int(8),                                                // 2: i8
        AirType::Int(32),                                               // 3: i32
        AirType::Float,                                                 // 4: f32
        AirType::Pointer { pointee: Some(4), addr_space: 1 },           // 5: f32* device
        AirType::Pointer { pointee: Some(2), addr_space: 1 },           // 6: i8* device
        AirType::Function { ret: 0, params: vec![5, 5, 6, 3, 3], vararg: false }, // 7: kernel fn
        AirType::Function { ret: 4, params: vec![4], vararg: false },             // 8: f32(f32)
        AirType::Function { ret: 1, params: vec![1], vararg: false },             // 9: i1(i1)
        AirType::Function { ret: 4, params: vec![4, 3], vararg: false },          // 10: f32(f32, i32)
    ];

    // Module values: 0=kernel, 1=simd_sum, 2=simd_any, 3=simd_max, 4=simd_shuffle_down,
    // 5=simd_prefix_inclusive_sum, 6=simd_prefix_exclusive_sum, 7=quad_sum,
    // 8=0, 9=1, 10=64, 11=128, 12=192, 13=256, 14=320, 15=999.0f, 16=i8(1), 17=i8(0),
    // 18=2, 19=3, 20=4.
    let module_values = vec![
        AirValue { ty: 7, kind: AirValueKind::Function(0) },
        AirValue { ty: 8, kind: AirValueKind::Function(1) },
        AirValue { ty: 9, kind: AirValueKind::Function(2) },
        AirValue { ty: 8, kind: AirValueKind::Function(3) },
        AirValue { ty: 10, kind: AirValueKind::Function(4) },
        AirValue { ty: 8, kind: AirValueKind::Function(5) },
        AirValue { ty: 8, kind: AirValueKind::Function(6) },
        AirValue { ty: 8, kind: AirValueKind::Function(7) },
        AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(64)) },
        AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(128)) },
        AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(192)) },
        AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(256)) },
        AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(320)) },
        AirValue { ty: 4, kind: AirValueKind::Const(AirConst::Float32(999.0)) },
        AirValue { ty: 2, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: 2, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(3)) },
        AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(4)) },
    ];
    let mv_len = module_values.len();
    let arg_in = mv_len;
    let arg_out = mv_len + 1;
    let arg_flags = mv_len + 2;
    let arg_lid = mv_len + 3;
    let arg_sgid = mv_len + 4;

    let mut local_values = Vec::new();
    for (i, &ty) in [5usize, 5, 6, 3, 3].iter().enumerate() {
        local_values.push(AirValue {
            ty,
            kind: AirValueKind::Arg(i),
        });
    }
    let mut add_lv = |ty: usize| -> usize {
        let id = mv_len + local_values.len();
        local_values.push(AirValue {
            ty,
            kind: AirValueKind::Inst,
        });
        id
    };

    let v_pin = add_lv(5);
    let v_x = add_lv(4);
    let v_sum = add_lv(4);
    let v_pout0 = add_lv(5);
    let v_is_nan = add_lv(1);
    let v_any_nan = add_lv(1);
    let v_max = add_lv(4);
    let v_max_phi = add_lv(4);
    let v_idx1 = add_lv(3);
    let v_pout1 = add_lv(5);
    let v_is_sg0 = add_lv(1);
    let v_shuf = add_lv(4);
    let v_shuf_phi = add_lv(4);
    let v_idx2 = add_lv(3);
    let v_pout2 = add_lv(5);
    let v_inc = add_lv(4);
    let v_idx3 = add_lv(3);
    let v_pout3 = add_lv(5);
    let v_exc = add_lv(4);
    let v_idx4 = add_lv(3);
    let v_pout4 = add_lv(5);
    let v_qsum = add_lv(4);
    let v_idx5 = add_lv(3);
    let v_pout5 = add_lv(5);
    let v_pflag = add_lv(6);
    let v_fbyte = add_lv(2);

    // bb0: load x, simd_sum -> out[0..64], simd_any(isnan) -> br bb1/bb2
    let bb0 = AirBasicBlock {
        insts: vec![
            AirInst::Gep {
                result: v_pin,
                ty: 5,
                source_elem_ty: Some(4),
                base: arg_in,
                indices: vec![arg_lid],
            },
            AirInst::Load {
                result: v_x,
                ty: 4,
                ptr: v_pin,
                align: 4,
            },
            AirInst::Call {
                result: Some(v_sum),
                ty: 4,
                callee: 1,
                args: vec![v_x],
            },
            AirInst::Gep {
                result: v_pout0,
                ty: 5,
                source_elem_ty: Some(4),
                base: arg_out,
                indices: vec![arg_lid],
            },
            AirInst::Store {
                ptr: v_pout0,
                val: v_sum,
                align: 4,
            },
            AirInst::Cmp {
                result: v_is_nan,
                ty: 1,
                pred: CmpPred::FUno,
                lhs: v_x,
                rhs: v_x,
            },
            AirInst::Call {
                result: Some(v_any_nan),
                ty: 1,
                callee: 2,
                args: vec![v_is_nan],
            },
            AirInst::CondBr {
                cond: v_any_nan,
                true_dest: 1,
                false_dest: 2,
            },
        ],
    };
    // bb1 (any_nan == true): branch with sentinel 999.0
    let bb1 = AirBasicBlock {
        insts: vec![AirInst::Br { dest: 3 }],
    };
    // bb2 (any_nan == false): simd_max(x) inside non-uniform else branch
    let bb2 = AirBasicBlock {
        insts: vec![
            AirInst::Call {
                result: Some(v_max),
                ty: 4,
                callee: 3,
                args: vec![v_x],
            },
            AirInst::Br { dest: 3 },
        ],
    };
    // bb3: store max -> out[64..128], then non-uniform if (sg_id == 0) { shuffle_down(x, 1) }
    let bb3 = AirBasicBlock {
        insts: vec![
            AirInst::Phi {
                result: v_max_phi,
                ty: 4,
                incoming: vec![(15, 1), (v_max, 2)],
            },
            AirInst::BinOp {
                result: v_idx1,
                ty: 3,
                op: BinOp::Add,
                lhs: arg_lid,
                rhs: 10,
            },
            AirInst::Gep {
                result: v_pout1,
                ty: 5,
                source_elem_ty: Some(4),
                base: arg_out,
                indices: vec![v_idx1],
            },
            AirInst::Store {
                ptr: v_pout1,
                val: v_max_phi,
                align: 4,
            },
            AirInst::Cmp {
                result: v_is_sg0,
                ty: 1,
                pred: CmpPred::IEq,
                lhs: arg_sgid,
                rhs: 8,
            },
            AirInst::CondBr {
                cond: v_is_sg0,
                true_dest: 4,
                false_dest: 5,
            },
        ],
    };
    // bb4 (sg_id == 0): simd_shuffle_down(x, 1)
    let bb4 = AirBasicBlock {
        insts: vec![
            AirInst::Call {
                result: Some(v_shuf),
                ty: 4,
                callee: 4,
                args: vec![v_x, 9],
            },
            AirInst::Br { dest: 5 },
        ],
    };
    // bb5: store shuffle_down, prefix_inclusive_sum, prefix_exclusive_sum, quad_sum, and subword byte flag
    let bb5 = AirBasicBlock {
        insts: vec![
            AirInst::Phi {
                result: v_shuf_phi,
                ty: 4,
                incoming: vec![(v_shuf, 4), (15, 3)],
            },
            AirInst::BinOp {
                result: v_idx2,
                ty: 3,
                op: BinOp::Add,
                lhs: arg_lid,
                rhs: 11,
            },
            AirInst::Gep {
                result: v_pout2,
                ty: 5,
                source_elem_ty: Some(4),
                base: arg_out,
                indices: vec![v_idx2],
            },
            AirInst::Store {
                ptr: v_pout2,
                val: v_shuf_phi,
                align: 4,
            },
            AirInst::Call {
                result: Some(v_inc),
                ty: 4,
                callee: 5,
                args: vec![v_x],
            },
            AirInst::BinOp {
                result: v_idx3,
                ty: 3,
                op: BinOp::Add,
                lhs: arg_lid,
                rhs: 12,
            },
            AirInst::Gep {
                result: v_pout3,
                ty: 5,
                source_elem_ty: Some(4),
                base: arg_out,
                indices: vec![v_idx3],
            },
            AirInst::Store {
                ptr: v_pout3,
                val: v_inc,
                align: 4,
            },
            AirInst::Call {
                result: Some(v_exc),
                ty: 4,
                callee: 6,
                args: vec![v_x],
            },
            AirInst::BinOp {
                result: v_idx4,
                ty: 3,
                op: BinOp::Add,
                lhs: arg_lid,
                rhs: 13,
            },
            AirInst::Gep {
                result: v_pout4,
                ty: 5,
                source_elem_ty: Some(4),
                base: arg_out,
                indices: vec![v_idx4],
            },
            AirInst::Store {
                ptr: v_pout4,
                val: v_exc,
                align: 4,
            },
            AirInst::Call {
                result: Some(v_qsum),
                ty: 4,
                callee: 7,
                args: vec![v_x],
            },
            AirInst::BinOp {
                result: v_idx5,
                ty: 3,
                op: BinOp::Add,
                lhs: arg_lid,
                rhs: 14,
            },
            AirInst::Gep {
                result: v_pout5,
                ty: 5,
                source_elem_ty: Some(4),
                base: arg_out,
                indices: vec![v_idx5],
            },
            AirInst::Store {
                ptr: v_pout5,
                val: v_qsum,
                align: 4,
            },
            AirInst::Gep {
                result: v_pflag,
                ty: 6,
                source_elem_ty: Some(2),
                base: arg_flags,
                indices: vec![arg_lid],
            },
            AirInst::Select {
                result: v_fbyte,
                ty: 2,
                cond: v_is_sg0,
                true_val: 16,
                false_val: 17,
            },
            AirInst::Store {
                ptr: v_pflag,
                val: v_fbyte,
                align: 1,
            },
            AirInst::Ret { val: None },
        ],
    };

    let make_proto = |name: &str, vid: usize, func_ty: usize, ret_ty: usize, params: Vec<usize>| {
        AirFunction {
            name: name.to_string(),
            value_id: vid,
            func_ty,
            ret_ty,
            param_tys: params,
            is_proto: true,
            section: String::new(),
            blocks: Vec::new(),
            local_values: Vec::new(),
            arg_value_base: mv_len,
            strtab_range: None,
        }
    };

    let functions = vec![
        AirFunction {
            name: "baseline_sg_emul_test".to_string(),
            value_id: 0,
            func_ty: 7,
            ret_ty: 0,
            param_tys: vec![5, 5, 6, 3, 3],
            is_proto: false,
            section: String::new(),
            blocks: vec![bb0, bb1, bb2, bb3, bb4, bb5],
            local_values,
            arg_value_base: mv_len,
            strtab_range: None,
        },
        make_proto("air.simd_sum.f32", 1, 8, 4, vec![4]),
        make_proto("air.simd_any.i1", 2, 9, 1, vec![1]),
        make_proto("air.simd_max.f32", 3, 8, 4, vec![4]),
        make_proto("air.simd_shuffle_down.f32", 4, 10, 4, vec![4, 3]),
        make_proto("air.simd_prefix_inclusive_sum.f32", 5, 8, 4, vec![4]),
        make_proto("air.simd_prefix_exclusive_sum.f32", 6, 8, 4, vec![4]),
        make_proto("air.quad_sum.f32", 7, 8, 4, vec![4]),
    ];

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
    let s_lid = add_md(AirMd::String("air.thread_index_in_threadgroup".to_string()));
    let s_sg = add_md(AirMd::String("air.simdgroup_index_in_threadgroup".to_string()));
    let v0 = add_md(AirMd::Value { ty: 3, val: 8 });  // 0
    let v1 = add_md(AirMd::Value { ty: 3, val: 9 });  // 1
    let v2 = add_md(AirMd::Value { ty: 3, val: 18 }); // 2
    let v3 = add_md(AirMd::Value { ty: 3, val: 19 }); // 3
    let v4 = add_md(AirMd::Value { ty: 3, val: 20 }); // 4
    let v_fn = add_md(AirMd::Value { ty: 7, val: 0 });
    let empty_node = add_md(AirMd::Node(vec![]));
    let md_a0 = add_md(AirMd::Node(vec![
        Some(v0), Some(s_buf), Some(s_loc), Some(v0), Some(s_rd), Some(s_as), Some(v1),
    ]));
    let md_a1 = add_md(AirMd::Node(vec![
        Some(v1), Some(s_buf), Some(s_loc), Some(v1), Some(s_rw), Some(s_as), Some(v1),
    ]));
    let md_a2 = add_md(AirMd::Node(vec![
        Some(v2), Some(s_buf), Some(s_loc), Some(v2), Some(s_rw), Some(s_as), Some(v1),
    ]));
    let md_a3 = add_md(AirMd::Node(vec![Some(v3), Some(s_lid)]));
    let md_a4 = add_md(AirMd::Node(vec![Some(v4), Some(s_sg)]));
    let args_list = add_md(AirMd::Node(vec![
        Some(md_a0), Some(md_a1), Some(md_a2), Some(md_a3), Some(md_a4),
    ]));
    let kernel_md = add_md(AirMd::Node(vec![Some(v_fn), Some(empty_node), Some(args_list)]));
    let mut named_metadata = BTreeMap::new();
    named_metadata.insert("air.kernel".to_string(), vec![kernel_md]);

    let air = AirModule {
        types,
        globals: Vec::new(),
        functions,
        module_values,
        metadata,
        named_metadata,
        sections: Vec::new(),
        target_triple: "air64-apple-macosx14.0.0".to_string(),
        data_layout: String::new(),
    };

    let opts = CompileOptions {
        workgroup_size: [64, 1, 1],
        matrix_tier: SubgroupMatrixTier::Baseline,
        ..Default::default()
    };
    let lowered = air2_naga::lower_kernel(&air, "baseline_sg_emul_test", &opts)
        .expect("Baseline T2 subgroup emulation lowering failed");
    assert!(!lowered.uses_subgroups, "Baseline T2 must have uses_subgroups=false");
    let wgsl = to_wgsl(&lowered).expect("Baseline T2 WGSL emit failed");
    validate_pure_baseline_wgsl(&wgsl, "baseline_sg_emul_test");
    assert!(wgsl.contains("_air2_sg_emul"), "expected _air2_sg_emul scratchpad");
    assert!(
        wgsl.contains("atomicAnd") && wgsl.contains("atomicOr"),
        "expected atomicAnd+atomicOr for sub-word i8 store"
    );

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(gpu) = WgpuHarness::try_new_with_subgroups(false) {
        // Subgroup 0 (lanes 0..31): finite values 1.0..=32.0
        // Subgroup 1 (lanes 32..63): contains a NaN at lane 40, testing divergent subgroupAny branch!
        let mut inp = vec![0.0f32; 64];
        for (i, slot) in inp.iter_mut().enumerate().take(32) {
            *slot = (i + 1) as f32;
        }
        for (i, slot) in inp.iter_mut().enumerate().skip(32) {
            *slot = (i - 31) as f32 * 0.5;
        }
        inp[40] = f32::NAN;

        let out_init = vec![0.0f32; 384];
        let flags_init = vec![0u8; 64];
        let res = gpu.run_compute(
            &wgsl,
            &lowered.entry_point,
            &[
                (0, &f32_slice_to_bytes(&inp), false),
                (1, &f32_slice_to_bytes(&out_init), true),
                (2, &flags_init, true),
            ],
            [1, 1, 1],
        );
        let out = bytes_to_f32_vec(&res[&1]);
        let flags = &res[&2];

        // 1. simd_sum for sg0: 1+2+...+32 = 528.0
        for (lane, &val) in out.iter().enumerate().take(32) {
            assert!((val - 528.0).abs() < 1e-4, "sg0 simd_sum lane {lane}: {val}");
        }
        // 2. simd_max (sg0 = 32.0 via else branch) vs sentinel 999.0 (sg1 = any_nan true!)
        for lane in 0..32 {
            assert_eq!(out[64 + lane], 32.0, "sg0 simd_max lane {lane}");
        }
        for lane in 32..64 {
            assert_eq!(out[64 + lane], 999.0, "sg1 any_nan sentinel lane {lane}");
        }
        // 3. simd_shuffle_down(x, 1) inside if (sg_id == 0)
        for lane in 0..31 {
            assert_eq!(out[128 + lane], inp[lane + 1], "sg0 shuffle_down lane {lane}");
        }
        for lane in 32..64 {
            assert_eq!(out[128 + lane], 999.0, "sg1 shuffle_down phi lane {lane}");
        }
        // 4. simd_prefix_inclusive_sum & exclusive_sum for sg0
        let mut running = 0.0f32;
        for lane in 0..32 {
            assert!((out[256 + lane] - running).abs() < 1e-4, "sg0 exc_scan lane {lane}");
            running += inp[lane];
            assert!((out[192 + lane] - running).abs() < 1e-4, "sg0 inc_scan lane {lane}");
        }
        // 5. quad_sum for sg0 (quads of 4 lanes)
        for q in 0..8 {
            let expected: f32 = (0..4).map(|k| inp[q * 4 + k]).sum();
            for k in 0..4 {
                assert!((out[320 + q * 4 + k] - expected).abs() < 1e-4, "quad_sum q={q} k={k}");
            }
        }
        // 6. concurrent sub-word i8 flags via atomicAnd + atomicOr
        for (i, &flag) in flags.iter().enumerate().take(64) {
            let expected = if i < 32 { 1u8 } else { 0u8 };
            assert_eq!(flag, expected, "subword flag mismatch at lane {i}");
        }
        println!("[WebGPU Tier 2 PASS] baseline_sg_emul_test (all simd/quad ops + predication + atomicAnd/Or)");
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn play_demo_92_kernels_baseline_t2_naga_and_gpu_e2e() {
    let path = std::env::var("AIR2_PLAY_DEMO_METALLIB")
        .unwrap_or_else(|_| "/tmp/emlx-wasm-build/mlx-play-demo.metallib".to_string());
    let Ok(mlx_bytes) = std::fs::read(&path) else {
        eprintln!("[air2-naga] skipping 92-kernel PlayDemo Baseline T2 test: {path} not found");
        return;
    };

    // 1. Validate EVERY compute kernel in the 92-kernel PlayDemo metallib under T0, T1, AND
    //    pure Baseline T2 (0 enable subgroups in T2, 0 atomicCompareExchangeWeak across all tiers).
    let names = list_metallib_compute_kernels(&mlx_bytes).expect("failed to list kernels");
    assert_eq!(names.len(), 92, "expected all 92 PlayDemo kernels");
    let base_opts = CompileOptions {
        workgroup_size: [64, 1, 1],
        matrix_tier: SubgroupMatrixTier::Baseline,
        ..Default::default()
    };
    for tier in [
        SubgroupMatrixTier::SubgroupMatrix,
        SubgroupMatrixTier::Subgroups,
        SubgroupMatrixTier::Baseline,
    ] {
        let mut total_bytes = 0usize;
        for name in &names {
            let opts = CompileOptions {
                workgroup_size: if name.contains("steel_gemm") {
                    [32, 2, 2]
                } else {
                    [64, 1, 1]
                },
                matrix_tier: tier,
                ..Default::default()
            };
            let lowered = compile_metallib_kernel_to_naga(&mlx_bytes, name, &opts)
                .unwrap_or_else(|e| panic!("tier={} lower failed for '{name}': {e}", tier.as_str()));
            let wgsl = to_wgsl(&lowered).expect("to_wgsl failed");
            total_bytes += wgsl.len();
            assert!(
                !wgsl.contains("atomicCompareExchangeWeak"),
                "tier={} kernel '{name}' must not emit atomicCompareExchangeWeak",
                tier.as_str()
            );
            if tier == SubgroupMatrixTier::Baseline {
                assert!(
                    !lowered.uses_subgroups,
                    "Baseline T2 kernel '{name}' unexpectedly set uses_subgroups=true"
                );
                validate_pure_baseline_wgsl(&wgsl, name);
            }
        }
        println!(
            "[Naga {} PASS] {}/{} PlayDemo kernels validated ({total_bytes} B WGSL, 0 CAS)",
            tier.as_str(),
            names.len(),
            names.len()
        );
    }

    let Some(gpu_base) = WgpuHarness::try_new_with_subgroups(false) else {
        return;
    };

    // 2. all_reduce_sumfloat32 (Baseline T2, zero subgroup extensions)
    {
        let n = 500usize;
        let inp: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.125) - 10.0).collect();
        let expected: f32 = inp.iter().sum();
        let out_init = vec![0.0f32; 1];
        let lowered =
            compile_metallib_kernel_to_naga(&mlx_bytes, "all_reduce_sumfloat32", &base_opts)
                .unwrap();
        let wgsl = to_wgsl(&lowered).unwrap();
        validate_pure_baseline_wgsl(&wgsl, "all_reduce_sumfloat32");
        let res = gpu_base.run_compute(
            &wgsl,
            &lowered.entry_point,
            &[
                (0, &f32_slice_to_bytes(&inp), false),
                (1, &f32_slice_to_bytes(&out_init), true),
                (2, &u32_slice_to_bytes(&[n as u32]), false),
                (3, &u32_slice_to_bytes(&[n as u32]), false),
            ],
            [1, 1, 1],
        );
        let got = bytes_to_f32_vec(&res[&1])[0];
        assert!(
            (got - expected).abs() < 1e-2,
            "all_reduce_sumfloat32 mismatch: got {got} expected {expected}"
        );
        println!("[WebGPU Baseline T2 PASS] all_reduce_sumfloat32: got={got} expected={expected}");
    }

    // 3. all_reduce_sumuint8 (Baseline T2)
    {
        let n = 300usize;
        let inp: Vec<u8> = (0..n).map(|i| (i % 7) as u8).collect();
        let expected: u32 = inp.iter().map(|&b| u32::from(b)).sum();
        let out_init = vec![0u32; 1];
        let lowered =
            compile_metallib_kernel_to_naga(&mlx_bytes, "all_reduce_sumuint8", &base_opts).unwrap();
        let wgsl = to_wgsl(&lowered).unwrap();
        validate_pure_baseline_wgsl(&wgsl, "all_reduce_sumuint8");
        let res = gpu_base.run_compute(
            &wgsl,
            &lowered.entry_point,
            &[
                (0, &inp, false),
                (1, &u32_slice_to_bytes(&out_init), true),
                (2, &u32_slice_to_bytes(&[n as u32]), false),
                (3, &u32_slice_to_bytes(&[n as u32]), false),
            ],
            [1, 1, 1],
        );
        let got = bytes_to_u32_vec(&res[&1])[0];
        assert_eq!(got, expected, "all_reduce_sumuint8 mismatch");
        println!("[WebGPU Baseline T2 PASS] all_reduce_sumuint8: got={got} expected={expected}");
    }

    // 4. row_reduce_small_1_reduce_sumfloat32 & row_reduce_small_1_reduce_maxfloat32
    //    (non-row_size >= 32 triggers the subgroup reduction path, including NaN propagation!)
    {
        let rows = 4usize;
        let non_row_size = 36usize; // >= 32 -> takes subgroup branch!
        let row_size = 5usize; // non-multiple of 4 -> exercises loop + tail
        let row_stride = non_row_size * row_size;
        let mut inp = vec![0.0f32; rows * row_stride];
        for r in 0..rows {
            for i in 0..row_stride {
                inp[r * row_stride + i] = (((r * 17 + i * 13) % 31) as f32 - 15.0) * 0.25;
            }
        }
        let shape = [rows as u32];
        let strides = [row_stride as u32, 0u32];

        // 4a. row_reduce_small_1_reduce_sumfloat32
        let lowered_sum = compile_metallib_kernel_to_naga(
            &mlx_bytes,
            "row_reduce_small_1_reduce_sumfloat32",
            &base_opts,
        )
        .unwrap();
        let wgsl_sum = to_wgsl(&lowered_sum).unwrap();
        validate_pure_baseline_wgsl(&wgsl_sum, "row_reduce_small_1_reduce_sumfloat32");
        let out_init = vec![0.0f32; rows];
        let res_sum = gpu_base.run_compute(
            &wgsl_sum,
            &lowered_sum.entry_point,
            &[
                (0, &f32_slice_to_bytes(&inp), false),
                (1, &f32_slice_to_bytes(&out_init), true),
                (2, &u32_slice_to_bytes(&[row_size as u32]), false),
                (3, &u32_slice_to_bytes(&[non_row_size as u32]), false),
                (4, &u32_slice_to_bytes(&shape), false),
                (5, &u32_slice_to_bytes(&strides), false),
                (6, &u32_slice_to_bytes(&[1u32]), false),
                (8, &u32_slice_to_bytes(&[row_size as u32]), false),
            ],
            [1, rows as u32, 1],
        );
        let got_sum = bytes_to_f32_vec(&res_sum[&1]);
        for r in 0..rows {
            let exp: f32 = inp[r * row_stride..(r + 1) * row_stride].iter().sum();
            assert!(
                (got_sum[r] - exp).abs() < 1e-3,
                "row_reduce_sum row {r}: got {} expected {exp}",
                got_sum[r]
            );
        }
        println!("[WebGPU Baseline T2 PASS] row_reduce_small_1_reduce_sumfloat32 ({rows}x{row_stride})");

        // 4b. row_reduce_small_1_reduce_maxfloat32 (with row 2 containing a NaN!)
        let mut inp_max = inp.clone();
        inp_max[2 * row_stride + 77] = f32::NAN;
        let lowered_max = compile_metallib_kernel_to_naga(
            &mlx_bytes,
            "row_reduce_small_1_reduce_maxfloat32",
            &base_opts,
        )
        .unwrap();
        let wgsl_max = to_wgsl(&lowered_max).unwrap();
        validate_pure_baseline_wgsl(&wgsl_max, "row_reduce_small_1_reduce_maxfloat32");
        let res_max = gpu_base.run_compute(
            &wgsl_max,
            &lowered_max.entry_point,
            &[
                (0, &f32_slice_to_bytes(&inp_max), false),
                (1, &f32_slice_to_bytes(&out_init), true),
                (2, &u32_slice_to_bytes(&[row_size as u32]), false),
                (3, &u32_slice_to_bytes(&[non_row_size as u32]), false),
                (4, &u32_slice_to_bytes(&shape), false),
                (5, &u32_slice_to_bytes(&strides), false),
                (6, &u32_slice_to_bytes(&[1u32]), false),
                (8, &u32_slice_to_bytes(&[row_size as u32]), false),
            ],
            [1, rows as u32, 1],
        );
        let got_max = bytes_to_f32_vec(&res_max[&1]);
        for r in 0..rows {
            if r == 2 {
                assert!(got_max[r].is_nan(), "row_reduce_max row 2 expected NaN, got {}", got_max[r]);
            } else {
                let exp = inp_max[r * row_stride..(r + 1) * row_stride]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                assert_eq!(got_max[r], exp, "row_reduce_max row {r}");
            }
        }
        println!("[WebGPU Baseline T2 PASS] row_reduce_small_1_reduce_maxfloat32 (finite + NaN rows)");
    }

    // 5. argmax_float32 (4 rows x 137 cols, 2 subgroups -> tests predicated if(sg_id == 0)!)
    {
        let rows = 4usize;
        let cols = 137usize;
        let mut inp = vec![-100.0f32; rows * cols];
        let expected_idx = [0u32, 37, 99, 136];
        for r in 0..rows {
            for c in 0..cols {
                inp[r * cols + c] = ((c as f32) * 0.01) - 2.0;
            }
            inp[r * cols + expected_idx[r] as usize] = 42.5;
        }
        let out_init = vec![0u32; rows];
        let lowered =
            compile_metallib_kernel_to_naga(&mlx_bytes, "argmax_float32", &base_opts).unwrap();
        let wgsl = to_wgsl(&lowered).unwrap();
        validate_pure_baseline_wgsl(&wgsl, "argmax_float32");
        let res = gpu_base.run_compute(
            &wgsl,
            &lowered.entry_point,
            &[
                (0, &f32_slice_to_bytes(&inp), false),
                (1, &u32_slice_to_bytes(&out_init), true),
                (2, &u32_slice_to_bytes(&[rows as u32]), false),
                (3, &u32_slice_to_bytes(&[cols as u32, 0u32]), false),
                (4, &u32_slice_to_bytes(&[1u32, 0u32]), false),
                (5, &u32_slice_to_bytes(&[1u32]), false),
                (6, &u32_slice_to_bytes(&[1u32]), false),
                (7, &u32_slice_to_bytes(&[cols as u32]), false),
            ],
            [1, rows as u32, 1],
        );
        let got = bytes_to_u32_vec(&res[&1]);
        assert_eq!(got, expected_idx, "argmax_float32 mismatch");
        println!("[WebGPU Baseline T2 PASS] argmax_float32 ({rows}x{cols}): exact {got:?}");
    }

    // 6. gemv_float32_bm1_bn1_sm8_sn4_tm4_tn4_nc0_axpby0 (M=19 unaligned, K=73 -> predicated!)
    {
        let m = 19usize;
        let k = 73usize;
        let mat: Vec<f32> = (0..m * k)
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.1)
            .collect();
        let x: Vec<f32> = (0..k)
            .map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * 0.1)
            .collect();
        let y_init = vec![0.0f32; m];
        let gemv_opts = CompileOptions {
            workgroup_size: [32, 1, 1],
            matrix_tier: SubgroupMatrixTier::Baseline,
            ..Default::default()
        };
        let lowered = compile_metallib_kernel_to_naga(
            &mlx_bytes,
            "gemv_float32_bm1_bn1_sm8_sn4_tm4_tn4_nc0_axpby0",
            &gemv_opts,
        )
        .unwrap();
        let wgsl = to_wgsl(&lowered).unwrap();
        validate_pure_baseline_wgsl(&wgsl, "gemv_float32_bm1_bn1_sm8_sn4_tm4_tn4_nc0_axpby0");
        let res = gpu_base.run_compute(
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
            [(m as u32).div_ceil(32), 1, 1],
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
            assert!(err < 1e-4, "gemv_float32 row {r}: got {} expected {acc}", got[r]);
        }
        println!("[WebGPU Baseline T2 PASS] gemv_float32 ({m}x{k}, unaligned): max_err={max_err:.2e}");
    }

    // 7. gemv_t_float32_bm1_bn2_sm8_sn4_tm4_tn4_nc0_axpby0 (K=73, N=45 unaligned)
    {
        let k = 73usize;
        let n = 45usize;
        let mat: Vec<f32> = (0..k * n)
            .map(|i| (((i * 5 + 2) % 23) as f32 - 11.0) * 0.1)
            .collect();
        let x: Vec<f32> = (0..k)
            .map(|i| (((i * 13 + 1) % 19) as f32 - 9.0) * 0.1)
            .collect();
        let y_init = vec![0.0f32; n];
        let lowered = compile_metallib_kernel_to_naga(
            &mlx_bytes,
            "gemv_t_float32_bm1_bn2_sm8_sn4_tm4_tn4_nc0_axpby0",
            &base_opts,
        )
        .unwrap();
        let wgsl = to_wgsl(&lowered).unwrap();
        validate_pure_baseline_wgsl(&wgsl, "gemv_t_float32_bm1_bn2_sm8_sn4_tm4_tn4_nc0_axpby0");
        let res = gpu_base.run_compute(
            &wgsl,
            &lowered.entry_point,
            &[
                (0, &f32_slice_to_bytes(&mat), false),
                (1, &f32_slice_to_bytes(&x), false),
                (3, &f32_slice_to_bytes(&y_init), true),
                (4, &u32_slice_to_bytes(&[k as u32]), false),
                (5, &u32_slice_to_bytes(&[n as u32]), false),
                (6, &u32_slice_to_bytes(&[n as u32]), false),
                (11, &u32_slice_to_bytes(&[0u32, 0u32]), false),
                (12, &u32_slice_to_bytes(&[0u32, 0u32]), false),
            ],
            [(n as u32).div_ceil(32), 1, 1],
        );
        let got = bytes_to_f32_vec(&res[&3]);
        let mut max_err = 0.0f32;
        for c in 0..n {
            let mut acc = 0.0f32;
            for r in 0..k {
                acc = mat[r * n + c].mul_add(x[r], acc);
            }
            let err = (got[c] - acc).abs();
            max_err = max_err.max(err);
            assert!(err < 1e-4, "gemv_t_float32 col {c}: got {} expected {acc}", got[c]);
        }
        println!("[WebGPU Baseline T2 PASS] gemv_t_float32 ({k}x{n}, unaligned): max_err={max_err:.2e}");
    }

    // 8. g2_Greaterint32 (concurrent byte stores via atomicAnd + atomicOr, Safari WebKit fix)
    {
        let rows = 4usize;
        let cols = 64usize;
        let a: Vec<u32> = (0..rows * cols).map(|i| ((i as i32) - 100) as u32).collect();
        let b: Vec<u32> = (0..rows * cols)
            .map(|i| ((((i * 3) % 256) as i32) - 100) as u32)
            .collect();
        let out_init = vec![0xAAu8; rows * cols]; // pre-fill non-zero to prove atomicAnd clears old bits!
        let strides = [cols as u32, 0u32, 1u32, 0u32];
        let lowered =
            compile_metallib_kernel_to_naga(&mlx_bytes, "g2_Greaterint32", &base_opts).unwrap();
        let wgsl = to_wgsl(&lowered).unwrap();
        validate_pure_baseline_wgsl(&wgsl, "g2_Greaterint32");
        assert!(wgsl.contains("atomicAnd") && wgsl.contains("atomicOr"));
        let res = gpu_base.run_compute(
            &wgsl,
            &lowered.entry_point,
            &[
                (0, &u32_slice_to_bytes(&a), false),
                (1, &u32_slice_to_bytes(&b), false),
                (2, &out_init, true),
                (3, &u32_slice_to_bytes(&strides), false),
                (4, &u32_slice_to_bytes(&strides), false),
            ],
            [1, rows as u32, 1],
        );
        let got = &res[&2];
        for i in 0..rows * cols {
            let exp = u8::from((a[i] as i32) > (b[i] as i32));
            assert_eq!(got[i], exp, "g2_Greaterint32 mismatch at {i}");
        }
        println!("[WebGPU Baseline T2 PASS] g2_Greaterint32 ({rows}x{cols} concurrent bytes): bit-exact");
    }

    // 9. steel_gemm_fused_nn_float32_float32_bm64_bn64_bk16_wm2_wn2 (aligned 256x256x256):
    //    Verify 0 atomics, < 32 KB WGSL (FC branch pruning + dead local compaction), and exact GPU result.
    {
        let m = 256usize;
        let n = 256usize;
        let k = 256usize;
        let a: Vec<f32> = (0..m * k)
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.125)
            .collect();
        let b: Vec<f32> = (0..k * n)
            .map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * 0.125)
            .collect();
        let tiles_n = (n as u32).div_ceil(64);
        let tiles_m = (m as u32).div_ceil(64);
        let k_iters = (k as u32) / 16;
        let params_words: [u32; 18] = [
            m as u32, n as u32, k as u32, k as u32, n as u32, n as u32, tiles_n, tiles_m, 0, 0, 0,
            0, 0, 0, 0, k_iters, 0, 0,
        ];
        let mut fcs = BTreeMap::new();
        fcs.insert(10, FunctionConstantValue::Bool(false));
        fcs.insert(100, FunctionConstantValue::Bool(false));
        fcs.insert(110, FunctionConstantValue::Bool(false));
        fcs.insert(200, FunctionConstantValue::Bool(true));
        fcs.insert(201, FunctionConstantValue::Bool(true));
        fcs.insert(202, FunctionConstantValue::Bool(true));
        let gemm_opts = CompileOptions {
            workgroup_size: [32, 2, 2],
            function_constants: fcs,
            matrix_tier: SubgroupMatrixTier::Baseline,
            ..Default::default()
        };
        let lowered = compile_metallib_kernel_to_naga(
            &mlx_bytes,
            "steel_gemm_fused_nn_float32_float32_bm64_bn64_bk16_wm2_wn2",
            &gemm_opts,
        )
        .unwrap();
        let wgsl = to_wgsl(&lowered).unwrap();
        validate_pure_baseline_wgsl(&wgsl, "steel_gemm_bm64_aligned");
        assert!(
            !wgsl.contains("atomic"),
            "steel_gemm_bm64 aligned must emit ZERO atomics"
        );
        assert!(
            wgsl.len() < 32_768,
            "steel_gemm_bm64 aligned WGSL regressed past 32 KiB: {} bytes",
            wgsl.len()
        );
        let d_init = vec![0.0f32; m * n];
        let res = gpu_base.run_compute(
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
        for idx in 0..256usize {
            let r = (idx * 37) % m;
            let c = (idx * 53) % n;
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc = a[r * k + kk].mul_add(b[kk * n + c], acc);
            }
            let err = (got[r * n + c] - acc).abs();
            max_err = max_err.max(err);
            assert!(
                err < 1e-5,
                "steel_gemm_bm64 Baseline T2 mismatch at ({r},{c}): got {} expected {acc}",
                got[r * n + c]
            );
        }
        println!(
            "[WebGPU Baseline T2 PASS] steel_gemm_bm64 (256x256x256, {} B WGSL, 0 atomics): max_err={max_err:.2e}",
            wgsl.len()
        );
    }
}

#[test]
fn i64_barrett_divmod_borrow_and_bool_xor_gpu_numerical_e2e() {
    use air2_core::air_ir::{
        AirBasicBlock, AirConst, AirFunction, AirInst, AirMd, AirModule, AirType, AirValue,
        AirValueKind, BinOp, CastOp, CmpPred, MdId, TypeId, ValueId,
    };
    use std::collections::BTreeMap;

    // Synthetic kernel computing 6 u32 outputs per lane `gid` from 4 u32 inputs `[n, magic, rhs, shift]`:
    //   out[gid*6 + 0] = trunc(((mul(zext(magic), zext(n)) >> 32) + zext(n)) >> zext(shift))
    //   out[gid*6 + 1] = trunc((zext(n) - zext(rhs)) >> 32)   (borrow word: 0 or 0xFFFFFFFF)
    //   out[gid*6 + 2] = trunc(full64_mul)                     (low 32 bits of (n_hi:n) * (rhs_hi:magic))
    //   out[gid*6 + 3] = trunc(full64_mul >> 32)               (high 32 bits including cross terms)
    //   out[gid*6 + 4] = zext(icmp sgt i64 zext(n), 0)         (signed compare on zero-extended i64)
    //   out[gid*6 + 5] = (xor(a, true) << 0) | (xor(a, b) << 1) | (icmp_eq(a, b) << 2)
    let ty_void: TypeId = 0;
    let ty_i1: TypeId = 1;
    let ty_i32: TypeId = 2;
    let ty_i64: TypeId = 3;
    let ty_ptr_u32: TypeId = 4;
    let ty_fn: TypeId = 5;
    let types = vec![
        AirType::Void,
        AirType::Int(1),
        AirType::Int(32),
        AirType::Int(64),
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_u32, ty_ptr_u32, ty_i32],
            vararg: false,
        },
    ];

    // Module values:
    // 0: kernel fn
    // 1..7: i32 0, 1, 2, 3, 4, 5, 6
    // 8: i64 0, 9: i64 32, 10: i64 0x0000_0002_0000_0000, 11: i64 0x0000_0003_0000_0000
    // 12: i1 true
    let module_values = vec![
        AirValue {
            ty: ty_fn,
            kind: AirValueKind::Function(0),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(0)),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(1)),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(2)),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(3)),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(4)),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(5)),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(6)),
        },
        AirValue {
            ty: ty_i64,
            kind: AirValueKind::Const(AirConst::Int(0)),
        },
        AirValue {
            ty: ty_i64,
            kind: AirValueKind::Const(AirConst::Int(32)),
        },
        AirValue {
            ty: ty_i64,
            kind: AirValueKind::Const(AirConst::Int(0x0000_0002_0000_0000)),
        },
        AirValue {
            ty: ty_i64,
            kind: AirValueKind::Const(AirConst::Int(0x0000_0003_0000_0000)),
        },
        AirValue {
            ty: ty_i1,
            kind: AirValueKind::Const(AirConst::Int(1)),
        },
    ];
    let mv_len = module_values.len();
    let mut local_values = vec![
        AirValue {
            ty: ty_ptr_u32,
            kind: AirValueKind::Arg(0),
        },
        AirValue {
            ty: ty_ptr_u32,
            kind: AirValueKind::Arg(1),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Arg(2),
        },
    ];
    let v_in = mv_len;
    let v_out = mv_len + 1;
    let v_gid = mv_len + 2;
    let mut push_v = |ty: TypeId| -> ValueId {
        let id = mv_len + local_values.len();
        local_values.push(AirValue {
            ty,
            kind: AirValueKind::Inst,
        });
        id
    };

    let v_in_base = push_v(ty_i32);
    let v_i1 = push_v(ty_i32);
    let v_i2 = push_v(ty_i32);
    let v_i3 = push_v(ty_i32);
    let v_p0 = push_v(ty_ptr_u32);
    let v_p1 = push_v(ty_ptr_u32);
    let v_p2 = push_v(ty_ptr_u32);
    let v_p3 = push_v(ty_ptr_u32);
    let v_n = push_v(ty_i32);
    let v_magic = push_v(ty_i32);
    let v_rhs = push_v(ty_i32);
    let v_shift = push_v(ty_i32);

    let v_n64 = push_v(ty_i64);
    let v_magic64 = push_v(ty_i64);
    let v_rhs64 = push_v(ty_i64);
    let v_shift64 = push_v(ty_i64);
    let v_prod = push_v(ty_i64);
    let v_mul_hi = push_v(ty_i64);
    let v_sum = push_v(ty_i64);
    let v_q64 = push_v(ty_i64);
    let v_q32 = push_v(ty_i32);

    let v_diff = push_v(ty_i64);
    let v_diff_hi = push_v(ty_i64);
    let v_diff_hi32 = push_v(ty_i32);

    let v_full_a = push_v(ty_i64);
    let v_full_b = push_v(ty_i64);
    let v_full_p = push_v(ty_i64);
    let v_full_lo = push_v(ty_i32);
    let v_full_hi64 = push_v(ty_i64);
    let v_full_hi = push_v(ty_i32);

    let v_sgt_b = push_v(ty_i1);
    let v_sgt_u32 = push_v(ty_i32);

    let v_ba = push_v(ty_i1);
    let v_bb = push_v(ty_i1);
    let v_not_a = push_v(ty_i1);
    let v_xor_ab = push_v(ty_i1);
    let v_eq_ab = push_v(ty_i1);
    let v_b0 = push_v(ty_i32);
    let v_b1 = push_v(ty_i32);
    let v_b2 = push_v(ty_i32);
    let v_b1_sh = push_v(ty_i32);
    let v_b2_sh = push_v(ty_i32);
    let v_b01 = push_v(ty_i32);
    let v_bpack = push_v(ty_i32);

    let v_ob = push_v(ty_i32);
    let v_o1_idx = push_v(ty_i32);
    let v_o2_idx = push_v(ty_i32);
    let v_o3_idx = push_v(ty_i32);
    let v_o4_idx = push_v(ty_i32);
    let v_o5_idx = push_v(ty_i32);
    let v_op0 = push_v(ty_ptr_u32);
    let v_op1 = push_v(ty_ptr_u32);
    let v_op2 = push_v(ty_ptr_u32);
    let v_op3 = push_v(ty_ptr_u32);
    let v_op4 = push_v(ty_ptr_u32);
    let v_op5 = push_v(ty_ptr_u32);

    let insts = vec![
        AirInst::BinOp { result: v_in_base, ty: ty_i32, op: BinOp::Mul, lhs: v_gid, rhs: 5 },
        AirInst::BinOp { result: v_i1, ty: ty_i32, op: BinOp::Add, lhs: v_in_base, rhs: 2 },
        AirInst::BinOp { result: v_i2, ty: ty_i32, op: BinOp::Add, lhs: v_in_base, rhs: 3 },
        AirInst::BinOp { result: v_i3, ty: ty_i32, op: BinOp::Add, lhs: v_in_base, rhs: 4 },
        AirInst::Gep { result: v_p0, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_in, indices: vec![v_in_base] },
        AirInst::Gep { result: v_p1, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_in, indices: vec![v_i1] },
        AirInst::Gep { result: v_p2, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_in, indices: vec![v_i2] },
        AirInst::Gep { result: v_p3, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_in, indices: vec![v_i3] },
        AirInst::Load { result: v_n, ty: ty_i32, ptr: v_p0, align: 4 },
        AirInst::Load { result: v_magic, ty: ty_i32, ptr: v_p1, align: 4 },
        AirInst::Load { result: v_rhs, ty: ty_i32, ptr: v_p2, align: 4 },
        AirInst::Load { result: v_shift, ty: ty_i32, ptr: v_p3, align: 4 },
        AirInst::Cast { result: v_n64, ty: ty_i64, op: CastOp::ZExt, operand: v_n },
        AirInst::Cast { result: v_magic64, ty: ty_i64, op: CastOp::ZExt, operand: v_magic },
        AirInst::Cast { result: v_rhs64, ty: ty_i64, op: CastOp::ZExt, operand: v_rhs },
        AirInst::Cast { result: v_shift64, ty: ty_i64, op: CastOp::ZExt, operand: v_shift },
        // Barrett fast_divmod
        AirInst::BinOp { result: v_prod, ty: ty_i64, op: BinOp::Mul, lhs: v_magic64, rhs: v_n64 },
        AirInst::BinOp { result: v_mul_hi, ty: ty_i64, op: BinOp::LShr, lhs: v_prod, rhs: 9 },
        AirInst::BinOp { result: v_sum, ty: ty_i64, op: BinOp::Add, lhs: v_mul_hi, rhs: v_n64 },
        AirInst::BinOp { result: v_q64, ty: ty_i64, op: BinOp::LShr, lhs: v_sum, rhs: v_shift64 },
        AirInst::Cast { result: v_q32, ty: ty_i32, op: CastOp::Trunc, operand: v_q64 },
        // 64-bit sub borrow
        AirInst::BinOp { result: v_diff, ty: ty_i64, op: BinOp::Sub, lhs: v_n64, rhs: v_rhs64 },
        AirInst::BinOp { result: v_diff_hi, ty: ty_i64, op: BinOp::LShr, lhs: v_diff, rhs: 9 },
        AirInst::Cast { result: v_diff_hi32, ty: ty_i32, op: CastOp::Trunc, operand: v_diff_hi },
        // 64x64 multiply with non-zero upper halves
        AirInst::BinOp { result: v_full_a, ty: ty_i64, op: BinOp::Or, lhs: v_n64, rhs: 10 },
        AirInst::BinOp { result: v_full_b, ty: ty_i64, op: BinOp::Or, lhs: v_magic64, rhs: 11 },
        AirInst::BinOp { result: v_full_p, ty: ty_i64, op: BinOp::Mul, lhs: v_full_a, rhs: v_full_b },
        AirInst::Cast { result: v_full_lo, ty: ty_i32, op: CastOp::Trunc, operand: v_full_p },
        AirInst::BinOp { result: v_full_hi64, ty: ty_i64, op: BinOp::LShr, lhs: v_full_p, rhs: 9 },
        AirInst::Cast { result: v_full_hi, ty: ty_i32, op: CastOp::Trunc, operand: v_full_hi64 },
        // Signed compare on zero-extended i64
        AirInst::Cmp { result: v_sgt_b, ty: ty_i1, pred: CmpPred::ISgt, lhs: v_n64, rhs: 8 },
        AirInst::Cast { result: v_sgt_u32, ty: ty_i32, op: CastOp::ZExt, operand: v_sgt_b },
        // Bool xor / eq
        AirInst::Cmp { result: v_ba, ty: ty_i1, pred: CmpPred::INe, lhs: v_n, rhs: 1 },
        AirInst::Cmp { result: v_bb, ty: ty_i1, pred: CmpPred::INe, lhs: v_rhs, rhs: 1 },
        AirInst::BinOp { result: v_not_a, ty: ty_i1, op: BinOp::Xor, lhs: v_ba, rhs: 12 },
        AirInst::BinOp { result: v_xor_ab, ty: ty_i1, op: BinOp::Xor, lhs: v_ba, rhs: v_bb },
        AirInst::Cmp { result: v_eq_ab, ty: ty_i1, pred: CmpPred::IEq, lhs: v_ba, rhs: v_bb },
        AirInst::Cast { result: v_b0, ty: ty_i32, op: CastOp::ZExt, operand: v_not_a },
        AirInst::Cast { result: v_b1, ty: ty_i32, op: CastOp::ZExt, operand: v_xor_ab },
        AirInst::Cast { result: v_b2, ty: ty_i32, op: CastOp::ZExt, operand: v_eq_ab },
        AirInst::BinOp { result: v_b1_sh, ty: ty_i32, op: BinOp::Shl, lhs: v_b1, rhs: 2 },
        AirInst::BinOp { result: v_b2_sh, ty: ty_i32, op: BinOp::Shl, lhs: v_b2, rhs: 3 },
        AirInst::BinOp { result: v_b01, ty: ty_i32, op: BinOp::Or, lhs: v_b0, rhs: v_b1_sh },
        AirInst::BinOp { result: v_bpack, ty: ty_i32, op: BinOp::Or, lhs: v_b01, rhs: v_b2_sh },
        // Store 6 outputs
        AirInst::BinOp { result: v_ob, ty: ty_i32, op: BinOp::Mul, lhs: v_gid, rhs: 7 },
        AirInst::BinOp { result: v_o1_idx, ty: ty_i32, op: BinOp::Add, lhs: v_ob, rhs: 2 },
        AirInst::BinOp { result: v_o2_idx, ty: ty_i32, op: BinOp::Add, lhs: v_ob, rhs: 3 },
        AirInst::BinOp { result: v_o3_idx, ty: ty_i32, op: BinOp::Add, lhs: v_ob, rhs: 4 },
        AirInst::BinOp { result: v_o4_idx, ty: ty_i32, op: BinOp::Add, lhs: v_ob, rhs: 5 },
        AirInst::BinOp { result: v_o5_idx, ty: ty_i32, op: BinOp::Add, lhs: v_ob, rhs: 6 },
        AirInst::Gep { result: v_op0, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_out, indices: vec![v_ob] },
        AirInst::Gep { result: v_op1, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_out, indices: vec![v_o1_idx] },
        AirInst::Gep { result: v_op2, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_out, indices: vec![v_o2_idx] },
        AirInst::Gep { result: v_op3, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_out, indices: vec![v_o3_idx] },
        AirInst::Gep { result: v_op4, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_out, indices: vec![v_o4_idx] },
        AirInst::Gep { result: v_op5, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_out, indices: vec![v_o5_idx] },
        AirInst::Store { ptr: v_op0, val: v_q32, align: 4 },
        AirInst::Store { ptr: v_op1, val: v_diff_hi32, align: 4 },
        AirInst::Store { ptr: v_op2, val: v_full_lo, align: 4 },
        AirInst::Store { ptr: v_op3, val: v_full_hi, align: 4 },
        AirInst::Store { ptr: v_op4, val: v_sgt_u32, align: 4 },
        AirInst::Store { ptr: v_op5, val: v_bpack, align: 4 },
        AirInst::Ret { val: None },
    ];

    let mut metadata = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = metadata.len();
        metadata.push(x);
        id
    };
    let s_buf = add_md(AirMd::String("air.buffer".to_string()));
    let s_loc = add_md(AirMd::String("air.location_index".to_string()));
    let s_rd = add_md(AirMd::String("air.read".to_string()));
    let s_rw = add_md(AirMd::String("air.read_write".to_string()));
    let s_as = add_md(AirMd::String("air.address_space".to_string()));
    let s_tpg = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let v0 = add_md(AirMd::Value { ty: ty_i32, val: 1 });
    let v1 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let v2 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let v_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let empty = add_md(AirMd::Node(vec![]));
    let a0 = add_md(AirMd::Node(vec![Some(v0), Some(s_buf), Some(s_loc), Some(v0), Some(s_rd), Some(s_as), Some(v1)]));
    let a1 = add_md(AirMd::Node(vec![Some(v1), Some(s_buf), Some(s_loc), Some(v1), Some(s_rw), Some(s_as), Some(v1)]));
    let a2 = add_md(AirMd::Node(vec![Some(v2), Some(s_tpg)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let root = add_md(AirMd::Node(vec![Some(v_fn), Some(empty), Some(args_md)]));
    let mut named_metadata = BTreeMap::new();
    named_metadata.insert("air.kernel".to_string(), vec![root]);

    let air = AirModule {
        types,
        globals: Vec::new(),
        functions: vec![AirFunction {
            name: "i64_barrett_and_bool_e2e".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_u32, ty_ptr_u32, ty_i32],
            is_proto: false,
            section: String::new(),
            blocks: vec![AirBasicBlock { insts }],
            local_values,
            arg_value_base: mv_len,
            strtab_range: None,
        }],
        module_values,
        metadata,
        named_metadata,
        sections: Vec::new(),
        target_triple: "air64-apple-macosx14.0.0".to_string(),
        data_layout: String::new(),
    };

    let cases: &[(u32, u32, u32, u32)] = &[
        // (n, magic, rhs, shift)
        (0, 0xAAAA_AAAB, 0, 1),
        (0, 0xAAAA_AAAB, 1, 1),
        (7, 0x9249_2493, 7, 2),
        (5, 0xAAAA_AAAB, 10, 1),
        (0x7FFF_FFFF, 0x9249_2493, 0, 2),
        (0x8000_0000, 0x9249_2493, 0x8000_0001, 2),
        (0xD000_0000, 0x9249_2493, 0xCFFF_FFFF, 2),
        (0xFFFF_FFFF, 0x9249_2493, 0xFFFF_FFFE, 2),
    ];

    let opts = CompileOptions {
        workgroup_size: [cases.len() as u32, 1, 1],
        matrix_tier: SubgroupMatrixTier::Baseline,
        ..Default::default()
    };
    let lowered = air2_naga::lower_kernel(&air, "i64_barrett_and_bool_e2e", &opts)
        .expect("lower i64_barrett_and_bool_e2e");
    let wgsl = to_wgsl(&lowered).expect("to_wgsl");
    validate_pure_baseline_wgsl(&wgsl, "i64_barrett_and_bool_e2e");

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(gpu) = WgpuHarness::try_new_with_subgroups(false) {
        let mut in_words = Vec::with_capacity(cases.len() * 4);
        for &(n, magic, rhs, shift) in cases {
            in_words.extend_from_slice(&[n, magic, rhs, shift]);
        }
        let out_init = vec![0u32; cases.len() * 6];
        let res = gpu.run_compute(
            &wgsl,
            &lowered.entry_point,
            &[
                (0, &u32_slice_to_bytes(&in_words), false),
                (1, &u32_slice_to_bytes(&out_init), true),
            ],
            [1, 1, 1],
        );
        let got = bytes_to_u32_vec(&res[&1]);
        for (i, &(n, magic, rhs, shift)) in cases.iter().enumerate() {
            let n64 = u64::from(n);
            let magic64 = u64::from(magic);
            let rhs64 = u64::from(rhs);
            let exp_q = (((magic64.wrapping_mul(n64) >> 32).wrapping_add(n64)) >> shift) as u32;
            let exp_diff_hi = (n64.wrapping_sub(rhs64) >> 32) as u32;
            let full_p = (n64 | 0x0000_0002_0000_0000u64)
                .wrapping_mul(magic64 | 0x0000_0003_0000_0000u64);
            let exp_full_lo = full_p as u32;
            let exp_full_hi = (full_p >> 32) as u32;
            let exp_sgt = u32::from((n64 as i64) > 0);
            let ba = n != 0;
            let bb = rhs != 0;
            let exp_bpack = u32::from(!ba) | (u32::from(ba ^ bb) << 1) | (u32::from(ba == bb) << 2);

            let base = i * 6;
            assert_eq!(got[base], exp_q, "case {i} Barrett quotient mismatch");
            assert_eq!(got[base + 1], exp_diff_hi, "case {i} sub borrow mismatch");
            assert_eq!(got[base + 2], exp_full_lo, "case {i} full64 mul lo mismatch");
            assert_eq!(got[base + 3], exp_full_hi, "case {i} full64 mul hi mismatch");
            assert_eq!(got[base + 4], exp_sgt, "case {i} signed zext i64 cmp mismatch");
            assert_eq!(got[base + 5], exp_bpack, "case {i} bool xor/eq mismatch");
        }
        println!(
            "[WebGPU PASS] i64 Barrett fast_divmod + carry/borrow + 64x64 mul + bool xor: {}/{} bit-exact",
            cases.len(),
            cases.len()
        );
    }
}

#[test]
fn signed_i64_negative_cmp_and_long_chain_gpu_numerical_e2e() {
    use air2_core::air_ir::{
        AirBasicBlock, AirConst, AirFunction, AirInst, AirMd, AirModule, AirType, AirValue,
        AirValueKind, BinOp, CastOp, CmpPred, MdId, TypeId, ValueId,
    };
    use std::collections::BTreeMap;

    let mut m = AirModule {
        types: Vec::new(),
        globals: Vec::new(),
        functions: Vec::new(),
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        sections: Vec::new(),
        target_triple: "air64-apple-macosx15.0.0".to_string(),
        data_layout: String::new(),
    };
    let mut push_ty = |t: AirType| -> TypeId {
        let id = m.types.len();
        m.types.push(t);
        id
    };
    let ty_void = push_ty(AirType::Void);
    let ty_i1 = push_ty(AirType::Int(1));
    let ty_i32 = push_ty(AirType::Int(32));
    let ty_i64 = push_ty(AirType::Int(64));
    let ty_f32 = push_ty(AirType::Float);
    let ty_ptr_u32 = push_ty(AirType::Pointer {
        pointee: Some(ty_i32),
        addr_space: 1,
    });
    let ty_fn = push_ty(AirType::Function {
        ret: ty_void,
        params: vec![ty_ptr_u32, ty_ptr_u32, ty_i32],
        vararg: false,
    });
    let ty_conv_fn = push_ty(AirType::Function {
        ret: ty_i64,
        params: vec![ty_f32],
        vararg: false,
    });
    let ty_min_fn = push_ty(AirType::Function {
        ret: ty_i64,
        params: vec![ty_i64, ty_i64],
        vararg: false,
    });

    // Inputs per case (4 u32s): [s_numer, s_denom, f_bits, zext_val]
    // Outputs per case (8 u32s):
    //   0: (sdiv(sext(s_numer), sext(s_denom)) < 5)
    //   1: (srem(sext(s_numer), sext(s_denom)) < 5)
    //   2: (fptosi(f) < 0)
    //   3: (air.convert.s.i64.f.f32(f) < 5)
    //   4: (freeze(sdiv) < 5) across block boundary
    //   5: (air.min.s.i64(sdiv, 5) < 0)
    //   6: (zext(zext_val) > 5)
    //   7: ((zext(zext_val) + 24 * 0x8000_0000u64) >> 32) across block boundary
    let module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_conv_fn, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_min_fn, kind: AirValueKind::Function(2) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },  // 3
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },  // 4
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },  // 5
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(3)) },  // 6
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(4)) },  // 7
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(5)) },  // 8
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(6)) },  // 9
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(7)) },  // 10
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(8)) },  // 11
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(0)) },  // 12
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(5)) },  // 13
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(32)) }, // 14
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(0x8000_0000)) }, // 15
    ];
    let mv_len = module_values.len();
    let mut local_values = vec![
        AirValue { ty: ty_ptr_u32, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_ptr_u32, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
    ];
    let v_in = mv_len;
    let v_out = mv_len + 1;
    let v_gid = mv_len + 2;
    let mut push_v = |ty: TypeId| -> ValueId {
        let id = mv_len + local_values.len();
        local_values.push(AirValue { ty, kind: AirValueKind::Inst });
        id
    };

    let v_ib = push_v(ty_i32);
    let v_i1 = push_v(ty_i32);
    let v_i2 = push_v(ty_i32);
    let v_i3 = push_v(ty_i32);
    let v_p0 = push_v(ty_ptr_u32);
    let v_p1 = push_v(ty_ptr_u32);
    let v_p2 = push_v(ty_ptr_u32);
    let v_p3 = push_v(ty_ptr_u32);
    let v_num = push_v(ty_i32);
    let v_den = push_v(ty_i32);
    let v_fbits = push_v(ty_i32);
    let v_zval = push_v(ty_i32);
    let v_f = push_v(ty_f32);
    let v_num64 = push_v(ty_i64);
    let v_den64 = push_v(ty_i64);
    let v_sdiv = push_v(ty_i64);
    let v_srem = push_v(ty_i64);
    let v_fptosi = push_v(ty_i64);
    let v_conv = push_v(ty_i64);
    let v_frozen = push_v(ty_i64);
    let v_smin = push_v(ty_i64);
    let v_z64 = push_v(ty_i64);

    let mut chain_vals = Vec::with_capacity(24);
    for _ in 0..24 {
        chain_vals.push(push_v(ty_i64));
    }
    let v_cond = push_v(ty_i1);

    let v_c0 = push_v(ty_i1);
    let v_c1 = push_v(ty_i1);
    let v_c2 = push_v(ty_i1);
    let v_c3 = push_v(ty_i1);
    let v_c4 = push_v(ty_i1);
    let v_c5 = push_v(ty_i1);
    let v_c6 = push_v(ty_i1);
    let v_r0 = push_v(ty_i32);
    let v_r1 = push_v(ty_i32);
    let v_r2 = push_v(ty_i32);
    let v_r3 = push_v(ty_i32);
    let v_r4 = push_v(ty_i32);
    let v_r5 = push_v(ty_i32);
    let v_r6 = push_v(ty_i32);
    let v_hi64 = push_v(ty_i64);
    let v_r7 = push_v(ty_i32);

    let v_ob = push_v(ty_i32);
    let mut o_idxs = Vec::with_capacity(8);
    let mut o_ptrs = Vec::with_capacity(8);
    for _ in 0..8 {
        o_idxs.push(push_v(ty_i32));
        o_ptrs.push(push_v(ty_ptr_u32));
    }

    let mut bb0_insts = vec![
        AirInst::BinOp { result: v_ib, ty: ty_i32, op: BinOp::Mul, lhs: v_gid, rhs: 7 },
        AirInst::BinOp { result: v_i1, ty: ty_i32, op: BinOp::Add, lhs: v_ib, rhs: 4 },
        AirInst::BinOp { result: v_i2, ty: ty_i32, op: BinOp::Add, lhs: v_ib, rhs: 5 },
        AirInst::BinOp { result: v_i3, ty: ty_i32, op: BinOp::Add, lhs: v_ib, rhs: 6 },
        AirInst::Gep { result: v_p0, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_in, indices: vec![v_ib] },
        AirInst::Gep { result: v_p1, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_in, indices: vec![v_i1] },
        AirInst::Gep { result: v_p2, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_in, indices: vec![v_i2] },
        AirInst::Gep { result: v_p3, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_in, indices: vec![v_i3] },
        AirInst::Load { result: v_num, ty: ty_i32, ptr: v_p0, align: 4 },
        AirInst::Load { result: v_den, ty: ty_i32, ptr: v_p1, align: 4 },
        AirInst::Load { result: v_fbits, ty: ty_i32, ptr: v_p2, align: 4 },
        AirInst::Load { result: v_zval, ty: ty_i32, ptr: v_p3, align: 4 },
        AirInst::Cast { result: v_f, ty: ty_f32, op: CastOp::BitCast, operand: v_fbits },
        AirInst::Cast { result: v_num64, ty: ty_i64, op: CastOp::SExt, operand: v_num },
        AirInst::Cast { result: v_den64, ty: ty_i64, op: CastOp::SExt, operand: v_den },
        AirInst::BinOp { result: v_sdiv, ty: ty_i64, op: BinOp::SDiv, lhs: v_num64, rhs: v_den64 },
        AirInst::BinOp { result: v_srem, ty: ty_i64, op: BinOp::SRem, lhs: v_num64, rhs: v_den64 },
        AirInst::Cast { result: v_fptosi, ty: ty_i64, op: CastOp::FpToSi, operand: v_f },
        AirInst::Call { result: Some(v_conv), ty: ty_i64, callee: 1, args: vec![v_f] },
        AirInst::Freeze { result: v_frozen, ty: ty_i64, val: v_sdiv },
        AirInst::Call { result: Some(v_smin), ty: ty_i64, callee: 2, args: vec![v_sdiv, 13] },
        AirInst::Cast { result: v_z64, ty: ty_i64, op: CastOp::ZExt, operand: v_zval },
    ];
    let mut prev = v_z64;
    for &cv in &chain_vals {
        bb0_insts.push(AirInst::BinOp {
            result: cv,
            ty: ty_i64,
            op: BinOp::Add,
            lhs: prev,
            rhs: 15,
        });
        prev = cv;
    }
    bb0_insts.push(AirInst::Cmp { result: v_cond, ty: ty_i1, pred: CmpPred::IUlt, lhs: v_gid, rhs: 11 });
    bb0_insts.push(AirInst::CondBr { cond: v_cond, true_dest: 1, false_dest: 2 });

    let mut bb1_insts = vec![
        AirInst::Cmp { result: v_c0, ty: ty_i1, pred: CmpPred::ISlt, lhs: v_sdiv, rhs: 13 },
        AirInst::Cmp { result: v_c1, ty: ty_i1, pred: CmpPred::ISlt, lhs: v_srem, rhs: 13 },
        AirInst::Cmp { result: v_c2, ty: ty_i1, pred: CmpPred::ISlt, lhs: v_fptosi, rhs: 12 },
        AirInst::Cmp { result: v_c3, ty: ty_i1, pred: CmpPred::ISlt, lhs: v_conv, rhs: 13 },
        AirInst::Cmp { result: v_c4, ty: ty_i1, pred: CmpPred::ISlt, lhs: v_frozen, rhs: 13 },
        AirInst::Cmp { result: v_c5, ty: ty_i1, pred: CmpPred::ISlt, lhs: v_smin, rhs: 12 },
        AirInst::Cmp { result: v_c6, ty: ty_i1, pred: CmpPred::ISgt, lhs: v_z64, rhs: 13 },
        AirInst::Cast { result: v_r0, ty: ty_i32, op: CastOp::ZExt, operand: v_c0 },
        AirInst::Cast { result: v_r1, ty: ty_i32, op: CastOp::ZExt, operand: v_c1 },
        AirInst::Cast { result: v_r2, ty: ty_i32, op: CastOp::ZExt, operand: v_c2 },
        AirInst::Cast { result: v_r3, ty: ty_i32, op: CastOp::ZExt, operand: v_c3 },
        AirInst::Cast { result: v_r4, ty: ty_i32, op: CastOp::ZExt, operand: v_c4 },
        AirInst::Cast { result: v_r5, ty: ty_i32, op: CastOp::ZExt, operand: v_c5 },
        AirInst::Cast { result: v_r6, ty: ty_i32, op: CastOp::ZExt, operand: v_c6 },
        AirInst::BinOp { result: v_hi64, ty: ty_i64, op: BinOp::LShr, lhs: prev, rhs: 14 },
        AirInst::Cast { result: v_r7, ty: ty_i32, op: CastOp::Trunc, operand: v_hi64 },
        AirInst::BinOp { result: v_ob, ty: ty_i32, op: BinOp::Mul, lhs: v_gid, rhs: 11 },
    ];
    let res_vals = [v_r0, v_r1, v_r2, v_r3, v_r4, v_r5, v_r6, v_r7];
    for i in 0..8 {
        bb1_insts.push(AirInst::BinOp {
            result: o_idxs[i],
            ty: ty_i32,
            op: BinOp::Add,
            lhs: v_ob,
            rhs: 3 + i,
        });
        bb1_insts.push(AirInst::Gep {
            result: o_ptrs[i],
            ty: ty_ptr_u32,
            source_elem_ty: Some(ty_i32),
            base: v_out,
            indices: vec![o_idxs[i]],
        });
        bb1_insts.push(AirInst::Store {
            ptr: o_ptrs[i],
            val: res_vals[i],
            align: 4,
        });
    }
    bb1_insts.push(AirInst::Br { dest: 2 });

    let mut metadata = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = metadata.len();
        metadata.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let empty = add_md(AirMd::Node(vec![]));
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 4 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 5 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_rd = add_md(AirMd::String("air.read".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_tid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rd), Some(m_as), Some(m_1)]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_rw), Some(m_as), Some(m_1)]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_tid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));

    m.module_values = module_values;
    m.functions = vec![
        AirFunction {
            name: "signed_i64_gpu_test".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_u32, ty_ptr_u32, ty_i32],
            is_proto: false,
            section: String::new(),
            blocks: vec![
                AirBasicBlock { insts: bb0_insts },
                AirBasicBlock { insts: bb1_insts },
                AirBasicBlock { insts: vec![AirInst::Ret { val: None }] },
            ],
            local_values,
            arg_value_base: mv_len,
            strtab_range: None,
        },
        AirFunction {
            name: "air.convert.s.i64.f.f32".to_string(),
            value_id: 1,
            func_ty: ty_conv_fn,
            ret_ty: ty_i64,
            param_tys: vec![ty_f32],
            is_proto: true,
            section: String::new(),
            blocks: Vec::new(),
            local_values: Vec::new(),
            arg_value_base: mv_len,
            strtab_range: None,
        },
        AirFunction {
            name: "air.min.s.i64".to_string(),
            value_id: 2,
            func_ty: ty_min_fn,
            ret_ty: ty_i64,
            param_tys: vec![ty_i64, ty_i64],
            is_proto: true,
            section: String::new(),
            blocks: Vec::new(),
            local_values: Vec::new(),
            arg_value_base: mv_len,
            strtab_range: None,
        },
    ];
    m.metadata = metadata;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let cases: &[(i32, i32, f32, u32)] = &[
        (-6, 2, -1.0, 0xFFFF_FFFF),
        (-7, 4, -3.0, 0x8000_0000),
        (i32::MIN, 1, -2147483648.0, 6),
        (12, 2, 10.0, 3),
        (0, 3, 0.0, 0),
        (-1, 1, -0.0, 5),
    ];
    let opts = CompileOptions {
        workgroup_size: [cases.len() as u32, 1, 1],
        ..Default::default()
    };
    let lowered = air2_naga::lower_kernel(&m, "signed_i64_gpu_test", &opts)
        .expect("signed i64 GPU test must lower");
    let wgsl = to_wgsl(&lowered).expect("WGSL emit");
    validate_pure_baseline_wgsl(&wgsl, "signed_i64_gpu_test");

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(gpu) = WgpuHarness::try_new_with_subgroups(false) {
        let mut in_words = Vec::with_capacity(cases.len() * 4);
        for &(num, den, fv, zval) in cases {
            in_words.extend_from_slice(&[num as u32, den as u32, fv.to_bits(), zval]);
        }
        let out_init = vec![0u32; cases.len() * 8];
        let res = gpu.run_compute(
            &wgsl,
            &lowered.entry_point,
            &[
                (0, &u32_slice_to_bytes(&in_words), false),
                (1, &u32_slice_to_bytes(&out_init), true),
            ],
            [1, 1, 1],
        );
        let got = bytes_to_u32_vec(&res[&1]);
        for (i, &(num, den, fv, zval)) in cases.iter().enumerate() {
            let q = i64::from(num) / i64::from(den);
            let r = i64::from(num) % i64::from(den);
            let fi = (fv as i32) as i64;
            let chain_hi = ((u64::from(zval) + 24u64 * 0x8000_0000u64) >> 32) as u32;
            let base = i * 8;
            assert_eq!(got[base], u32::from(q < 5), "case {i} sdiv < 5 mismatch");
            assert_eq!(got[base + 1], u32::from(r < 5), "case {i} srem < 5 mismatch");
            assert_eq!(got[base + 2], u32::from(fi < 0), "case {i} fptosi < 0 mismatch");
            assert_eq!(got[base + 3], u32::from(fi < 5), "case {i} convert.s < 5 mismatch");
            assert_eq!(got[base + 4], u32::from(q < 5), "case {i} freeze(sdiv) < 5 mismatch");
            assert_eq!(got[base + 5], u32::from(q.min(5) < 0), "case {i} smin < 0 mismatch");
            assert_eq!(got[base + 6], u32::from((u64::from(zval) as i64) > 5), "case {i} zext > 5 mismatch");
            assert_eq!(got[base + 7], chain_hi, "case {i} 24-op i64 chain hi mismatch");
        }
    }
}

#[test]
fn integer_cube_texture_sample_selects_exact_nearest_texel_gpu_e2e() {
    use air2_core::air_ir::{
        AirBasicBlock, AirConst, AirFunction, AirGlobal, AirInst, AirMd, AirModule, AirType,
        AirValue, AirValueKind, BinOp, MdId, TypeId, ValueId,
    };
    use std::collections::BTreeMap;

    // Kernel:
    //   binding 32 (tex 0): texturecube<uint, sample>
    //   binding 48 (constexpr samp 0): clamp_to_edge, mip_filter::none
    //   binding 0 (buf 0): input float4 directions (xyz used)
    //   binding 1 (buf 1): output uint4 sampled texels
    let mut m = AirModule {
        types: Vec::new(),
        globals: Vec::new(),
        functions: Vec::new(),
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        sections: Vec::new(),
        target_triple: "air64-apple-macosx15.0.0".to_string(),
        data_layout: String::new(),
    };
    let mut push_ty = |t: AirType| -> TypeId {
        let id = m.types.len();
        m.types.push(t);
        id
    };
    let ty_void = push_ty(AirType::Void);
    let ty_i32 = push_ty(AirType::Int(32));
    let ty_i8 = push_ty(AirType::Int(8));
    let ty_i1 = push_ty(AirType::Int(1));
    let ty_f32 = push_ty(AirType::Float);
    let ty_v3f = push_ty(AirType::Vector { elem: ty_f32, len: 3 });
    let ty_v4i = push_ty(AirType::Vector { elem: ty_i32, len: 4 });
    let ty_ptr1 = push_ty(AirType::Pointer { pointee: None, addr_space: 1 });
    let ty_ptr2 = push_ty(AirType::Pointer { pointee: None, addr_space: 2 });
    let ty_res = push_ty(AirType::Struct { name: None, fields: vec![ty_v4i, ty_i8], packed: false });
    let ty_i64 = push_ty(AirType::Int(64));
    let ty_samp_arr = push_ty(AirType::Array { elem: ty_i64, len: 2 });
    let ty_kfn = push_ty(AirType::Function {
        ret: ty_void,
        params: vec![ty_ptr1, ty_ptr1, ty_ptr1, ty_i32],
        vararg: false,
    });
    let ty_ifn = push_ty(AirType::Function {
        ret: ty_res,
        params: vec![ty_ptr1, ty_ptr2, ty_v3f, ty_i1, ty_f32, ty_f32, ty_i32],
        vararg: false,
    });

    m.module_values = vec![
        AirValue { ty: ty_kfn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_ifn, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) }, // 2
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) }, // 3
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) }, // 4
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(3)) }, // 5
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(4)) }, // 6
        AirValue { ty: ty_i1, kind: AirValueKind::Const(AirConst::Int(0)) },  // 7
        AirValue { ty: ty_f32, kind: AirValueKind::Const(AirConst::Float32(0.0)) }, // 8
        AirValue { ty: ty_v3f, kind: AirValueKind::Const(AirConst::Null) }, // 9
        AirValue { ty: ty_samp_arr, kind: AirValueKind::Const(AirConst::Data(vec![0x007b_ff00_0008_0049, 0])) }, // 10
        AirValue { ty: ty_ptr2, kind: AirValueKind::Global(0) }, // 11
    ];
    m.globals.push(AirGlobal {
        name: "__air_sampler_state".to_string(),
        value_id: 11,
        value_ty: ty_samp_arr,
        ptr_ty: ty_ptr2,
        addr_space: 2,
        is_const: true,
        section: String::new(),
        init_val: Some(10),
        strtab_range: None,
    });

    let base = m.module_values.len();
    let mut locals = vec![
        AirValue { ty: ty_ptr1, kind: AirValueKind::Arg(0) }, // tex
        AirValue { ty: ty_ptr1, kind: AirValueKind::Arg(1) }, // dirs (buf 0)
        AirValue { ty: ty_ptr1, kind: AirValueKind::Arg(2) }, // out  (buf 1)
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(3) },  // gid
    ];
    let (a_tex, a_dirs, a_out, a_gid) = (base, base + 1, base + 2, base + 3);
    let mut push_v = |ty: TypeId| -> ValueId {
        let id = base + locals.len();
        locals.push(AirValue { ty, kind: AirValueKind::Inst });
        id
    };
    let v_b = push_v(ty_i32);
    let v_i1 = push_v(ty_i32);
    let v_i2 = push_v(ty_i32);
    let v_p0 = push_v(ty_ptr1);
    let v_p1 = push_v(ty_ptr1);
    let v_p2 = push_v(ty_ptr1);
    let v_dx = push_v(ty_f32);
    let v_dy = push_v(ty_f32);
    let v_dz = push_v(ty_f32);
    let v_c0 = push_v(ty_v3f);
    let v_c1 = push_v(ty_v3f);
    let v_c2 = push_v(ty_v3f);
    let v_res = push_v(ty_res);
    let v_vec = push_v(ty_v4i);
    let v_op = push_v(ty_ptr1);

    m.functions = vec![
        AirFunction {
            name: "sample_cube_nearest".to_string(),
            value_id: 0,
            func_ty: ty_kfn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr1, ty_ptr1, ty_ptr1, ty_i32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: locals,
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::BinOp { result: v_b, ty: ty_i32, op: BinOp::Mul, lhs: a_gid, rhs: 6 },
                    AirInst::BinOp { result: v_i1, ty: ty_i32, op: BinOp::Add, lhs: v_b, rhs: 3 },
                    AirInst::BinOp { result: v_i2, ty: ty_i32, op: BinOp::Add, lhs: v_b, rhs: 4 },
                    AirInst::Gep { result: v_p0, ty: ty_ptr1, source_elem_ty: Some(ty_f32), base: a_dirs, indices: vec![v_b] },
                    AirInst::Gep { result: v_p1, ty: ty_ptr1, source_elem_ty: Some(ty_f32), base: a_dirs, indices: vec![v_i1] },
                    AirInst::Gep { result: v_p2, ty: ty_ptr1, source_elem_ty: Some(ty_f32), base: a_dirs, indices: vec![v_i2] },
                    AirInst::Load { result: v_dx, ty: ty_f32, ptr: v_p0, align: 4 },
                    AirInst::Load { result: v_dy, ty: ty_f32, ptr: v_p1, align: 4 },
                    AirInst::Load { result: v_dz, ty: ty_f32, ptr: v_p2, align: 4 },
                    AirInst::InsertElement { result: v_c0, ty: ty_v3f, vec: 9, elem: v_dx, index: 2 },
                    AirInst::InsertElement { result: v_c1, ty: ty_v3f, vec: v_c0, elem: v_dy, index: 3 },
                    AirInst::InsertElement { result: v_c2, ty: ty_v3f, vec: v_c1, elem: v_dz, index: 4 },
                    AirInst::Call {
                        result: Some(v_res),
                        ty: ty_res,
                        callee: 1,
                        args: vec![a_tex, 11, v_c2, 7, 8, 8, 2],
                    },
                    AirInst::ExtractValue { result: v_vec, ty: ty_v4i, agg: v_res, indices: vec![0] },
                    AirInst::Gep { result: v_op, ty: ty_ptr1, source_elem_ty: Some(ty_v4i), base: a_out, indices: vec![a_gid] },
                    AirInst::Store { ptr: v_op, val: v_vec, align: 16 },
                    AirInst::Ret { val: None },
                ],
            }],
        },
        AirFunction {
            name: "air.sample_texture_cube.u.v4i32".to_string(),
            value_id: 1,
            func_ty: ty_ifn,
            ret_ty: ty_res,
            param_tys: vec![ty_ptr1, ty_ptr2, ty_v3f, ty_i1, ty_f32, ty_f32, ty_i32],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: Vec::new(),
            blocks: Vec::new(),
        },
    ];
    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_kfn, val: 0 });
    let empty = add_md(AirMd::Node(vec![]));
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 4 });
    let m_3 = add_md(AirMd::Value { ty: ty_i32, val: 5 });
    let m_tex = add_md(AirMd::String("air.texture".to_string()));
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_rd = add_md(AirMd::String("air.read".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_tn = add_md(AirMd::String("air.arg_type_name".to_string()));
    let m_tval = add_md(AirMd::String("texturecube<uint, sample>".to_string()));
    let m_tid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_tex), Some(m_loc), Some(m_0), Some(m_rd), Some(m_tn), Some(m_tval)]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rd), Some(m_as), Some(m_1)]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_buf), Some(m_loc), Some(m_1), Some(m_rw), Some(m_as), Some(m_1)]));
    let a3 = add_md(AirMd::Node(vec![Some(m_3), Some(m_tid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2), Some(a3)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    let m_ss = add_md(AirMd::String("air.sampler_state".to_string()));
    let m_gv = add_md(AirMd::Value { ty: ty_ptr2, val: 11 });
    let ss_node = add_md(AirMd::Node(vec![Some(m_ss), Some(m_gv)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);
    m.named_metadata.insert("air.sampler_states".to_string(), vec![ss_node]);

    // Test all 6 faces x all 4 sub-texel quadrants (fu, fv) around texel (1, 2) on a 4x4 cube!
    // Quadrant offsets inside texel (1, 2): (1.25, 2.25), (1.75, 2.25), (1.25, 2.75), (1.75, 2.75).
    const FACE_DIM: u32 = 4;
    let quadrants: [(f32, f32); 4] = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)];
    let mut dirs_f32: Vec<f32> = Vec::new();
    let mut expected_rgba: Vec<[u32; 4]> = Vec::new();
    for face in 0u32..6 {
        for &(qf_u, qf_v) in &quadrants {
            let tx = 1u32;
            let ty = 2u32;
            let s = (tx as f32 + qf_u) / FACE_DIM as f32;
            let t = (ty as f32 + qf_v) / FACE_DIM as f32;
            let sc = 2.0 * s - 1.0;
            let tc = 2.0 * t - 1.0;
            // Inverse of Vulkan/WGSL cube projection table:
            let (rx, ry, rz) = match face {
                0 => (1.0, -tc, -sc),  // +X: sc=-rz, tc=-ry
                1 => (-1.0, -tc, sc),  // -X: sc=+rz, tc=-ry
                2 => (sc, 1.0, tc),    // +Y: sc=+rx, tc=+rz
                3 => (sc, -1.0, -tc),  // -Y: sc=+rx, tc=-rz
                4 => (sc, -tc, 1.0),   // +Z: sc=+rx, tc=-ry
                _ => (-sc, -tc, -1.0), // -Z: sc=-rx, tc=-ry
            };
            dirs_f32.extend_from_slice(&[rx, ry, rz, 0.0]);
            expected_rgba.push([face + 1, tx + 10, ty + 20, face * 100 + ty * 10 + tx]);
        }
    }

    let num_samples = expected_rgba.len() as u32;
    let opts = CompileOptions {
        workgroup_size: [num_samples, 1, 1],
        ..Default::default()
    };
    let lowered = air2_naga::lower_kernel(&m, "sample_cube_nearest", &opts)
        .expect("lower integer cube nearest kernel");
    let wgsl = to_wgsl(&lowered).expect("to_wgsl");

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(gpu) = WgpuHarness::try_new_with_subgroups(false) {
        let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("int-cube-tex"),
            size: wgpu::Extent3d {
                width: FACE_DIM,
                height: FACE_DIM,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::Cube),
        });
        let mut tex_words = Vec::with_capacity((FACE_DIM * FACE_DIM * 6 * 4) as usize);
        for face in 0u32..6 {
            for y in 0u32..FACE_DIM {
                for x in 0u32..FACE_DIM {
                    tex_words.extend_from_slice(&[
                        face + 1,
                        x + 10,
                        y + 20,
                        face * 100 + y * 10 + x,
                    ]);
                }
            }
        }
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &u32_slice_to_bytes(&tex_words),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(FACE_DIM * 16),
                rows_per_image: Some(FACE_DIM),
            },
            wgpu::Extent3d {
                width: FACE_DIM,
                height: FACE_DIM,
                depth_or_array_layers: 6,
            },
        );
        let tex_view = tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let in_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cube-dirs"),
            size: (dirs_f32.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&in_buf, 0, &f32_slice_to_bytes(&dirs_f32));
        let out_size = (expected_rgba.len() * 16) as u64;
        let out_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cube-out"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cube-rb"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sm = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("int-cube-sm"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let bgl = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("int-cube-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 32,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 48,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
            ],
        });
        let pl = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("int-cube-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipe = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("int-cube-pipe"),
            layout: Some(&pl),
            module: &sm,
            entry_point: Some(&lowered.entry_point),
            compilation_options: Default::default(),
            cache: None,
        });
        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("int-cube-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: in_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: out_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 32, resource: wgpu::BindingResource::TextureView(&tex_view) },
                wgpu::BindGroupEntry { binding: 48, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });
        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &readback, 0, out_size);
        gpu.queue.submit([enc.finish()]);
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let got = bytes_to_u32_vec(&slice.get_mapped_range().unwrap());
        for (i, exp) in expected_rgba.iter().enumerate() {
            let actual = [got[i * 4], got[i * 4 + 1], got[i * 4 + 2], got[i * 4 + 3]];
            assert_eq!(
                actual, *exp,
                "cube sample {i} (face {}, quad {}) must select exact nearest texel",
                i / 4,
                i % 4
            );
        }
    }
}

#[test]
fn outlined_helper_i64_params_and_return_gpu_numerical_e2e() {
    use air2_core::air_ir::{
        AirBasicBlock, AirConst, AirFunction, AirInst, AirMd, AirModule, AirType, AirValue,
        AirValueKind, BinOp, CmpPred, MdId, TypeId, ValueId,
    };
    use std::collections::BTreeMap;

    let mut m = AirModule {
        types: Vec::new(),
        globals: Vec::new(),
        functions: Vec::new(),
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        sections: Vec::new(),
        target_triple: "air64-apple-macosx15.0.0".to_string(),
        data_layout: String::new(),
    };
    let mut push_ty = |t: AirType| -> TypeId {
        let id = m.types.len();
        m.types.push(t);
        id
    };
    let ty_void = push_ty(AirType::Void);
    let ty_i1 = push_ty(AirType::Int(1));
    let ty_i32 = push_ty(AirType::Int(32));
    let ty_i64 = push_ty(AirType::Int(64));
    let ty_ptr_ro = push_ty(AirType::Pointer {
        pointee: Some(ty_i64),
        addr_space: 1,
    });
    let ty_ptr_rw = push_ty(AirType::Pointer {
        pointee: Some(ty_i64),
        addr_space: 1,
    });
    let ty_kfn = push_ty(AirType::Function {
        ret: ty_void,
        params: vec![ty_ptr_ro, ty_ptr_rw, ty_i32],
        vararg: false,
    });
    let ty_hfn = push_ty(AirType::Function {
        ret: ty_i64,
        params: vec![ty_i64, ty_i64],
        vararg: false,
    });

    const K_ADD: u64 = 0x0000_0005_8000_0003;
    const K_SHL: u64 = 13;
    const K_SHR: u64 = 17;

    // Module values:
    // 0: kernel, 1: helper, 2: i32 0, 3: i32 1, 4: i32 2,
    // 5: i64 K_SHL, 6: i64 K_SHR, 7: i64 K_ADD
    m.module_values = vec![
        AirValue { ty: ty_kfn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_hfn, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(K_SHL)) },
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(K_SHR)) },
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(K_ADD)) },
    ];
    let base = m.module_values.len();

    // Helper `mix_i64(a, b)`: 7 rounds (28 insts >= HELPER_MIN_INSTS) + signed compare + select.
    let mut h_locals = vec![
        AirValue { ty: ty_i64, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_i64, kind: AirValueKind::Arg(1) },
    ];
    let mut h_insts = Vec::new();
    let mut cur = base;
    let b_param = base + 1;
    for step in 0..7usize {
        let v_add = base + h_locals.len();
        h_locals.push(AirValue { ty: ty_i64, kind: AirValueKind::Inst });
        h_insts.push(AirInst::BinOp {
            result: v_add,
            ty: ty_i64,
            op: BinOp::Add,
            lhs: cur,
            rhs: if step % 2 == 0 { b_param } else { 7 },
        });
        let v_shl = base + h_locals.len();
        h_locals.push(AirValue { ty: ty_i64, kind: AirValueKind::Inst });
        h_insts.push(AirInst::BinOp {
            result: v_shl,
            ty: ty_i64,
            op: BinOp::Shl,
            lhs: v_add,
            rhs: 5,
        });
        let v_shr = base + h_locals.len();
        h_locals.push(AirValue { ty: ty_i64, kind: AirValueKind::Inst });
        h_insts.push(AirInst::BinOp {
            result: v_shr,
            ty: ty_i64,
            op: BinOp::LShr,
            lhs: v_add,
            rhs: 6,
        });
        let v_xor = base + h_locals.len();
        h_locals.push(AirValue { ty: ty_i64, kind: AirValueKind::Inst });
        h_insts.push(AirInst::BinOp {
            result: v_xor,
            ty: ty_i64,
            op: BinOp::Xor,
            lhs: v_shl,
            rhs: v_shr,
        });
        cur = v_xor;
    }
    let v_cmp = base + h_locals.len();
    h_locals.push(AirValue { ty: ty_i1, kind: AirValueKind::Inst });
    h_insts.push(AirInst::Cmp {
        result: v_cmp,
        ty: ty_i1,
        pred: CmpPred::ISlt,
        lhs: base,
        rhs: b_param,
    });
    let v_alt = base + h_locals.len();
    h_locals.push(AirValue { ty: ty_i64, kind: AirValueKind::Inst });
    h_insts.push(AirInst::BinOp {
        result: v_alt,
        ty: ty_i64,
        op: BinOp::Sub,
        lhs: cur,
        rhs: b_param,
    });
    let v_sel = base + h_locals.len();
    h_locals.push(AirValue { ty: ty_i64, kind: AirValueKind::Inst });
    h_insts.push(AirInst::Select {
        result: v_sel,
        ty: ty_i64,
        cond: v_cmp,
        true_val: cur,
        false_val: v_alt,
    });
    h_insts.push(AirInst::Ret { val: Some(v_sel) });

    // Kernel: for each thread i, loads (a, b) = (in[2*i], in[2*i+1]),
    // computes r1 = mix_i64(a, b), r2 = mix_i64(r1, b), writes r2 to out[i].
    let mut k_locals = vec![
        AirValue { ty: ty_ptr_ro, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_ptr_rw, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
    ];
    let mut push_k = |ty: TypeId| -> ValueId {
        let id = base + k_locals.len();
        k_locals.push(AirValue { ty, kind: AirValueKind::Inst });
        id
    };
    let v_idx0 = push_k(ty_i32);
    let v_idx1 = push_k(ty_i32);
    let vp0 = push_k(ty_ptr_ro);
    let vp1 = push_k(ty_ptr_ro);
    let va = push_k(ty_i64);
    let vb = push_k(ty_i64);
    let vr1 = push_k(ty_i64);
    let vr2 = push_k(ty_i64);
    let vout = push_k(ty_ptr_rw);

    m.functions = vec![
        AirFunction {
            name: "outlined_i64_e2e".to_string(),
            value_id: 0,
            func_ty: ty_kfn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_ro, ty_ptr_rw, ty_i32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: k_locals,
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::BinOp {
                        result: v_idx0,
                        ty: ty_i32,
                        op: BinOp::Mul,
                        lhs: base + 2,
                        rhs: 4,
                    },
                    AirInst::BinOp {
                        result: v_idx1,
                        ty: ty_i32,
                        op: BinOp::Add,
                        lhs: v_idx0,
                        rhs: 3,
                    },
                    AirInst::Gep {
                        result: vp0,
                        ty: ty_ptr_ro,
                        source_elem_ty: Some(ty_i64),
                        base,
                        indices: vec![v_idx0],
                    },
                    AirInst::Gep {
                        result: vp1,
                        ty: ty_ptr_ro,
                        source_elem_ty: Some(ty_i64),
                        base,
                        indices: vec![v_idx1],
                    },
                    AirInst::Load { result: va, ty: ty_i64, ptr: vp0, align: 8 },
                    AirInst::Load { result: vb, ty: ty_i64, ptr: vp1, align: 8 },
                    AirInst::Call {
                        result: Some(vr1),
                        ty: ty_i64,
                        callee: 1,
                        args: vec![va, vb],
                    },
                    AirInst::Call {
                        result: Some(vr2),
                        ty: ty_i64,
                        callee: 1,
                        args: vec![vr1, vb],
                    },
                    AirInst::Gep {
                        result: vout,
                        ty: ty_ptr_rw,
                        source_elem_ty: Some(ty_i64),
                        base: base + 1,
                        indices: vec![base + 2],
                    },
                    AirInst::Store { ptr: vout, val: vr2, align: 8 },
                    AirInst::Ret { val: None },
                ],
            }],
        },
        AirFunction {
            name: "mix_i64_helper".to_string(),
            value_id: 1,
            func_ty: ty_hfn,
            ret_ty: ty_i64,
            param_tys: vec![ty_i64, ty_i64],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: h_locals,
            blocks: vec![AirBasicBlock { insts: h_insts }],
        },
    ];

    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_kfn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 4 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_ro = add_md(AirMd::String("air.read".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_tid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_1), Some(m_ro)]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_1), Some(m_rw)]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_tid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let empty_md = add_md(AirMd::Node(vec![]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty_md), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let cases: &[(u64, u64)] = &[
        (0x0000_0001_FFFF_FFFF, 0x0000_0002_0000_0001),
        (0xFFFF_FFFF_FFFF_FFFB, 0x0000_0000_0000_0005), // negative vs positive signed cmp
        (0x8000_0000_0000_0000, 0x7FFF_FFFF_FFFF_FFFF), // i64::MIN vs i64::MAX
        (0xDEAD_BEEF_CAFE_BABE, 0x1234_5678_9ABC_DEF0),
        (0x0000_0000_FFFF_FFFF, 0x0000_0000_0000_0001), // bit 31 -> 32 carry
        (0xFFFF_FFFE_1234_5678, 0xFFFF_FFFF_8765_4321), // both negative
    ];
    let ref_mix = |a: u64, b: u64| -> u64 {
        let mut cur = a;
        for step in 0..7usize {
            let add = cur.wrapping_add(if step % 2 == 0 { b } else { K_ADD });
            cur = (add << K_SHL) ^ (add >> K_SHR);
        }
        if (a as i64) < (b as i64) {
            cur
        } else {
            cur.wrapping_sub(b)
        }
    };

    let opts = CompileOptions {
        workgroup_size: [cases.len() as u32, 1, 1],
        ..Default::default()
    };
    let lowered = air2_naga::lower_kernel(&m, "outlined_i64_e2e", &opts)
        .expect("outlined i64 helper kernel must lower cleanly");
    assert!(
        !lowered.module.functions.is_empty(),
        "expected mix_i64_helper to remain outlined in module.functions"
    );
    let wgsl = to_wgsl(&lowered).expect("to_wgsl");
    validate_pure_baseline_wgsl(&wgsl, "outlined_i64_e2e");

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(gpu) = WgpuHarness::try_new_with_subgroups(false) {
        let mut in_words = Vec::with_capacity(cases.len() * 4);
        for &(a, b) in cases {
            in_words.extend_from_slice(&[
                a as u32,
                (a >> 32) as u32,
                b as u32,
                (b >> 32) as u32,
            ]);
        }
        let out_init = vec![0u32; cases.len() * 2];
        let res = gpu.run_compute(
            &wgsl,
            &lowered.entry_point,
            &[
                (0, &u32_slice_to_bytes(&in_words), false),
                (1, &u32_slice_to_bytes(&out_init), true),
            ],
            [1, 1, 1],
        );
        let got = bytes_to_u32_vec(&res[&1]);
        for (i, &(a, b)) in cases.iter().enumerate() {
            let exp = ref_mix(ref_mix(a, b), b);
            let actual = u64::from(got[i * 2]) | (u64::from(got[i * 2 + 1]) << 32);
            assert_eq!(
                actual, exp,
                "case {i} outlined i64 helper mismatch: got 0x{actual:016x}, expected 0x{exp:016x}"
            );
        }
    }
}

#[test]
fn coalesced_subword_vectors_and_unaligned_partial_stores_gpu_numerical_e2e() {
    use air2_core::air_ir::{
        AirBasicBlock, AirConst, AirFunction, AirInst, AirMd, AirModule, AirType, AirValue,
        AirValueKind, BinOp, MdId, TypeId,
    };
    use std::collections::BTreeMap;

    fn build_vec_add_kernel(name: &str, elem_ty: AirType, len: u32, add_op: BinOp) -> AirModule {
        let mut m = AirModule {
            types: Vec::new(),
            globals: Vec::new(),
            functions: Vec::new(),
            module_values: Vec::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            sections: Vec::new(),
            target_triple: "air64-apple-macosx15.0.0".to_string(),
            data_layout: String::new(),
        };
        let mut push_ty = |t: AirType| -> TypeId {
            let id = m.types.len();
            m.types.push(t);
            id
        };
        let ty_void = push_ty(AirType::Void);
        let ty_i32 = push_ty(AirType::Int(32));
        let ty_elem = push_ty(elem_ty);
        let ty_vec = push_ty(AirType::Vector { elem: ty_elem, len });
        let ty_ptr = push_ty(
            AirType::Pointer {
                pointee: Some(ty_vec),
                addr_space: 1,
            },
        );
        let ty_fn = push_ty(AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr, ty_ptr, ty_ptr, ty_i32],
            vararg: false,
        });
        m.module_values = vec![
            AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(3)) },
        ];
        let base = m.module_values.len();
        let (a_x, a_y, a_out, a_tid) = (base, base + 1, base + 2, base + 3);
        let (v_px, v_py, v_x, v_y, v_sum, v_po) =
            (base + 4, base + 5, base + 6, base + 7, base + 8, base + 9);
        m.functions.push(AirFunction {
            name: name.to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr, ty_ptr, ty_ptr, ty_i32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![
                AirValue { ty: ty_ptr, kind: AirValueKind::Arg(0) },
                AirValue { ty: ty_ptr, kind: AirValueKind::Arg(1) },
                AirValue { ty: ty_ptr, kind: AirValueKind::Arg(2) },
                AirValue { ty: ty_i32, kind: AirValueKind::Arg(3) },
                AirValue { ty: ty_ptr, kind: AirValueKind::Inst },
                AirValue { ty: ty_ptr, kind: AirValueKind::Inst },
                AirValue { ty: ty_vec, kind: AirValueKind::Inst },
                AirValue { ty: ty_vec, kind: AirValueKind::Inst },
                AirValue { ty: ty_vec, kind: AirValueKind::Inst },
                AirValue { ty: ty_ptr, kind: AirValueKind::Inst },
            ],
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::Gep {
                        result: v_px,
                        ty: ty_ptr,
                        source_elem_ty: Some(ty_vec),
                        base: a_x,
                        indices: vec![a_tid],
                    },
                    AirInst::Gep {
                        result: v_py,
                        ty: ty_ptr,
                        source_elem_ty: Some(ty_vec),
                        base: a_y,
                        indices: vec![a_tid],
                    },
                    AirInst::Load { result: v_x, ty: ty_vec, ptr: v_px, align: 4 },
                    AirInst::Load { result: v_y, ty: ty_vec, ptr: v_py, align: 4 },
                    AirInst::BinOp { result: v_sum, ty: ty_vec, op: add_op, lhs: v_x, rhs: v_y },
                    AirInst::Gep {
                        result: v_po,
                        ty: ty_ptr,
                        source_elem_ty: Some(ty_vec),
                        base: a_out,
                        indices: vec![a_tid],
                    },
                    AirInst::Store { ptr: v_po, val: v_sum, align: 4 },
                    AirInst::Ret { val: None },
                ],
            }],
        });
        let mut md = Vec::new();
        let mut add_md = |x: AirMd| -> MdId {
            let id = md.len();
            md.push(x);
            id
        };
        let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
        let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 1 });
        let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
        let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
        let m_3 = add_md(AirMd::Value { ty: ty_i32, val: 4 });
        let m_buf = add_md(AirMd::String("air.buffer".to_string()));
        let m_loc = add_md(AirMd::String("air.location_index".to_string()));
        let m_rw = add_md(AirMd::String("air.read_write".to_string()));
        let m_as = add_md(AirMd::String("air.address_space".to_string()));
        let m_tid = add_md(AirMd::String("air.thread_index_in_threadgroup".to_string()));
        let empty = add_md(AirMd::Node(vec![]));
        let a0 = add_md(AirMd::Node(vec![
            Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rw), Some(m_as), Some(m_1),
        ]));
        let a1 = add_md(AirMd::Node(vec![
            Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_rw), Some(m_as), Some(m_1),
        ]));
        let a2 = add_md(AirMd::Node(vec![
            Some(m_2), Some(m_buf), Some(m_loc), Some(m_2), Some(m_rw), Some(m_as), Some(m_1),
        ]));
        let a3 = add_md(AirMd::Node(vec![Some(m_3), Some(m_tid)]));
        let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2), Some(a3)]));
        let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
        m.metadata = md;
        m.named_metadata.insert("air.kernel".to_string(), vec![root]);
        m
    }

    let opts = CompileOptions {
        workgroup_size: [16, 1, 1],
        ..Default::default()
    };

    // 1. `<4 x i8>` wrapping addition (tests masking overflowing byte sums into exact LE bytes).
    let m_u8 = build_vec_add_kernel("v4i8_add_e2e", AirType::Int(8), 4, BinOp::Add);
    let l_u8 = air2_naga::lower_kernel(&m_u8, "v4i8_add_e2e", &opts).unwrap();
    let w_u8 = to_wgsl(&l_u8).unwrap();
    assert!(!w_u8.contains("atomic"), "v4i8_add_e2e must emit zero atomics:\n{w_u8}");
    validate_pure_baseline_wgsl(&w_u8, "v4i8_add_e2e");

    // 2. `<2 x i16>` wrapping addition.
    let m_u16 = build_vec_add_kernel("v2i16_add_e2e", AirType::Int(16), 2, BinOp::Add);
    let l_u16 = air2_naga::lower_kernel(&m_u16, "v2i16_add_e2e", &opts).unwrap();
    let w_u16 = to_wgsl(&l_u16).unwrap();
    assert!(!w_u16.contains("atomic"), "v2i16_add_e2e must emit zero atomics:\n{w_u16}");
    validate_pure_baseline_wgsl(&w_u16, "v2i16_add_e2e");

    // 3. `<4 x half>` floating-point addition (2 coalesced u32 words per thread).
    let m_f16 = build_vec_add_kernel("v4f16_add_e2e", AirType::Half, 4, BinOp::FAdd);
    let l_f16 = air2_naga::lower_kernel(&m_f16, "v4f16_add_e2e", &opts).unwrap();
    let w_f16 = to_wgsl(&l_f16).unwrap();
    assert!(!w_f16.contains("atomic"), "v4f16_add_e2e must emit zero atomics:\n{w_f16}");
    validate_pure_baseline_wgsl(&w_f16, "v4f16_add_e2e");

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(gpu) = WgpuHarness::try_new_with_subgroups(false) {
        // Test <4 x i8> on GPU.
        let mut x_u8 = Vec::with_capacity(16);
        let mut y_u8 = Vec::with_capacity(16);
        let mut exp_u8 = Vec::with_capacity(16);
        for i in 0..16u32 {
            let a = [
                (i * 17 + 200) as u8,
                (i * 31 + 128) as u8,
                (i * 7 + 250) as u8,
                (i * 13 + 99) as u8,
            ];
            let b = [
                (i * 11 + 80) as u8,
                (i * 5 + 200) as u8,
                (i * 3 + 20) as u8,
                (i * 19 + 180) as u8,
            ];
            let s = [
                a[0].wrapping_add(b[0]),
                a[1].wrapping_add(b[1]),
                a[2].wrapping_add(b[2]),
                a[3].wrapping_add(b[3]),
            ];
            x_u8.push(u32::from_le_bytes(a));
            y_u8.push(u32::from_le_bytes(b));
            exp_u8.push(u32::from_le_bytes(s));
        }
        let res_u8 = gpu.run_compute(
            &w_u8,
            &l_u8.entry_point,
            &[
                (0, &u32_slice_to_bytes(&x_u8), false),
                (1, &u32_slice_to_bytes(&y_u8), false),
                (2, &u32_slice_to_bytes(&[0u32; 16]), true),
            ],
            [1, 1, 1],
        );
        assert_eq!(bytes_to_u32_vec(&res_u8[&2]), exp_u8, "<4 x i8> coalesced GPU mismatch");

        // Test <2 x i16> on GPU.
        let mut x_u16 = Vec::with_capacity(16);
        let mut y_u16 = Vec::with_capacity(16);
        let mut exp_u16 = Vec::with_capacity(16);
        for i in 0..16u32 {
            let a0 = (0xF000u32 + i * 1021) as u16;
            let a1 = (0x8000u32 + i * 2053) as u16;
            let b0 = (0x2345u32 + i * 503) as u16;
            let b1 = (0x9ABCu32 + i * 701) as u16;
            x_u16.push(u32::from(a0) | (u32::from(a1) << 16));
            y_u16.push(u32::from(b0) | (u32::from(b1) << 16));
            exp_u16.push(
                u32::from(a0.wrapping_add(b0)) | (u32::from(a1.wrapping_add(b1)) << 16),
            );
        }
        let res_u16 = gpu.run_compute(
            &w_u16,
            &l_u16.entry_point,
            &[
                (0, &u32_slice_to_bytes(&x_u16), false),
                (1, &u32_slice_to_bytes(&y_u16), false),
                (2, &u32_slice_to_bytes(&[0u32; 16]), true),
            ],
            [1, 1, 1],
        );
        assert_eq!(bytes_to_u32_vec(&res_u16[&2]), exp_u16, "<2 x i16> coalesced GPU mismatch");

        // Test <4 x half> on GPU (exact small integer/half-integer values with zero rounding error).
        let f32_to_f16 = |v: f32| -> u16 {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32;
            let frac = bits & 0x7F_FFFF;
            if exp == 0 {
                return sign;
            }
            let h_exp = (exp - 127 + 15) as u16;
            sign | (h_exp << 10) | ((frac >> 13) as u16)
        };
        let mut x_f16 = Vec::with_capacity(32);
        let mut y_f16 = Vec::with_capacity(32);
        let mut exp_f16 = Vec::with_capacity(32);
        for i in 0..16usize {
            let base_f = (i as f32) * 0.5;
            let a = [base_f + 1.0, -(base_f + 0.25), base_f * 2.0 + 0.5, 3.5 - base_f];
            let b = [0.5, 1.25, -0.75, 2.0];
            let s = [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
            x_f16.push(u32::from(f32_to_f16(a[0])) | (u32::from(f32_to_f16(a[1])) << 16));
            x_f16.push(u32::from(f32_to_f16(a[2])) | (u32::from(f32_to_f16(a[3])) << 16));
            y_f16.push(u32::from(f32_to_f16(b[0])) | (u32::from(f32_to_f16(b[1])) << 16));
            y_f16.push(u32::from(f32_to_f16(b[2])) | (u32::from(f32_to_f16(b[3])) << 16));
            exp_f16.push(u32::from(f32_to_f16(s[0])) | (u32::from(f32_to_f16(s[1])) << 16));
            exp_f16.push(u32::from(f32_to_f16(s[2])) | (u32::from(f32_to_f16(s[3])) << 16));
        }
        let res_f16 = gpu.run_compute(
            &w_f16,
            &l_f16.entry_point,
            &[
                (0, &u32_slice_to_bytes(&x_f16), false),
                (1, &u32_slice_to_bytes(&y_f16), false),
                (2, &u32_slice_to_bytes(&[0u32; 32]), true),
            ],
            [1, 1, 1],
        );
        assert_eq!(bytes_to_u32_vec(&res_f16[&2]), exp_f16, "<4 x half> coalesced GPU mismatch");

        // Test concurrent scalar i8 partial updates into the same 32-bit words via atomic fallback.
        let mut m_s8 = AirModule {
            types: Vec::new(),
            globals: Vec::new(),
            functions: Vec::new(),
            module_values: Vec::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            sections: Vec::new(),
            target_triple: "air64-apple-macosx15.0.0".to_string(),
            data_layout: String::new(),
        };
        let mut push_ty = |t: AirType| -> TypeId {
            let id = m_s8.types.len();
            m_s8.types.push(t);
            id
        };
        let ty_void = push_ty(AirType::Void);
        let ty_i8 = push_ty(AirType::Int(8));
        let ty_i32 = push_ty(AirType::Int(32));
        let ty_ptr_i8 = push_ty(AirType::Pointer {
            pointee: Some(ty_i8),
            addr_space: 1,
        });
        let ty_fn = push_ty(AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_i8, ty_i32],
            vararg: false,
        });
        m_s8.module_values = vec![
            AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0xA0)) },
        ];
        let base = m_s8.module_values.len();
        let (a_out, a_tid, v_val32, v_val8, v_p) = (base, base + 1, base + 2, base + 3, base + 4);
        m_s8.functions.push(AirFunction {
            name: "scalar_i8_partial_e2e".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_i8, ty_i32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![
                AirValue { ty: ty_ptr_i8, kind: AirValueKind::Arg(0) },
                AirValue { ty: ty_i32, kind: AirValueKind::Arg(1) },
                AirValue { ty: ty_i32, kind: AirValueKind::Inst },
                AirValue { ty: ty_i8, kind: AirValueKind::Inst },
                AirValue { ty: ty_ptr_i8, kind: AirValueKind::Inst },
            ],
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::BinOp {
                        result: v_val32,
                        ty: ty_i32,
                        op: BinOp::Add,
                        lhs: a_tid,
                        rhs: 3,
                    },
                    AirInst::Cast {
                        result: v_val8,
                        ty: ty_i8,
                        op: air2_core::air_ir::CastOp::Trunc,
                        operand: v_val32,
                    },
                    AirInst::Gep {
                        result: v_p,
                        ty: ty_ptr_i8,
                        source_elem_ty: Some(ty_i8),
                        base: a_out,
                        indices: vec![a_tid],
                    },
                    AirInst::Store { ptr: v_p, val: v_val8, align: 1 },
                    AirInst::Ret { val: None },
                ],
            }],
        });
        let mut md = Vec::new();
        let mut add_md = |x: AirMd| -> MdId {
            let id = md.len();
            md.push(x);
            id
        };
        let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
        let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 1 });
        let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
        let m_buf = add_md(AirMd::String("air.buffer".to_string()));
        let m_loc = add_md(AirMd::String("air.location_index".to_string()));
        let m_rw = add_md(AirMd::String("air.read_write".to_string()));
        let m_as = add_md(AirMd::String("air.address_space".to_string()));
        let m_tid = add_md(AirMd::String("air.thread_index_in_threadgroup".to_string()));
        let empty = add_md(AirMd::Node(vec![]));
        let a0 = add_md(AirMd::Node(vec![
            Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rw), Some(m_as), Some(m_1),
        ]));
        let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_tid)]));
        let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1)]));
        let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
        m_s8.metadata = md;
        m_s8.named_metadata.insert("air.kernel".to_string(), vec![root]);

        let l_s8 = air2_naga::lower_kernel(&m_s8, "scalar_i8_partial_e2e", &opts).unwrap();
        let w_s8 = to_wgsl(&l_s8).unwrap();
        assert!(
            w_s8.contains("atomicAnd(") && w_s8.contains("atomicOr("),
            "scalar i8 partial store must keep atomic fallback:\n{w_s8}"
        );
        validate_pure_baseline_wgsl(&w_s8, "scalar_i8_partial_e2e");
        let res_s8 = gpu.run_compute(
            &w_s8,
            &l_s8.entry_point,
            &[(0, &u32_slice_to_bytes(&[0xDEAD_BEEFu32; 4]), true)],
            [1, 1, 1],
        );
        let exp_s8: Vec<u32> = (0..4u32)
            .map(|w| {
                u32::from_le_bytes([
                    (0xA0 + w * 4) as u8,
                    (0xA0 + w * 4 + 1) as u8,
                    (0xA0 + w * 4 + 2) as u8,
                    (0xA0 + w * 4 + 3) as u8,
                ])
            })
            .collect();
        assert_eq!(
            bytes_to_u32_vec(&res_s8[&0]),
            exp_s8,
            "concurrent scalar i8 atomic partial updates must be race-free and bit-exact"
        );
    }
}

#[test]
fn predicated_int_div_rem_inactive_lanes_gpu_numerical_e2e() {
    use air2_core::air_ir::{
        AirBasicBlock, AirConst, AirFunction, AirInst, AirMd, AirModule, AirType, AirValue,
        AirValueKind, BinOp, CmpPred, MdId,
    };

    let mut m = AirModule {
        target_triple: String::new(),
        data_layout: String::new(),
        types: Vec::new(),
        module_values: Vec::new(),
        globals: Vec::new(),
        functions: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        sections: Vec::new(),
    };
    let mut push_ty = |t: AirType| -> usize {
        let id = m.types.len();
        m.types.push(t);
        id
    };
    let ty_void = push_ty(AirType::Void);
    let ty_i1 = push_ty(AirType::Int(1));
    let ty_i32 = push_ty(AirType::Int(32));
    let ty_ptr = push_ty(AirType::Pointer {
        pointee: Some(ty_i32),
        addr_space: 1,
    });
    let ty_fn = push_ty(AirType::Function {
        ret: ty_void,
        params: vec![ty_ptr, ty_i32],
        vararg: false,
    });
    let ty_sum = push_ty(AirType::Function {
        ret: ty_i32,
        params: vec![ty_i32],
        vararg: false,
    });
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_sum, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(100)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0x8000_0000)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(3)) },
    ];
    let base = m.module_values.len();
    let (a_out, a_tid) = (base, base + 1);
    let (v_cmp, v_sdiv_rhs, v_ud, v_ur, v_sd, v_sr, v_s0, v_s1, v_s2, v_sum, v_po) = (
        base + 2,
        base + 3,
        base + 4,
        base + 5,
        base + 6,
        base + 7,
        base + 8,
        base + 9,
        base + 10,
        base + 11,
        base + 12,
    );
    m.functions.push(AirFunction {
        name: "pred_div_rem_e2e".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_ptr, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr, kind: AirValueKind::Inst },
        ],
        blocks: vec![
            AirBasicBlock {
                insts: vec![
                    AirInst::Cmp {
                        result: v_cmp,
                        ty: ty_i1,
                        pred: CmpPred::IUge,
                        lhs: a_tid,
                        rhs: 7,
                    },
                    AirInst::CondBr {
                        cond: v_cmp,
                        true_dest: 1,
                        false_dest: 2,
                    },
                ],
            },
            AirBasicBlock {
                insts: vec![
                    // For lane 1 (inactive), sdiv_rhs = 1 - 2 = -1 while lhs = INT_MIN!
                    // For lane 0 (inactive), a_tid = 0 (div-by-zero!).
                    AirInst::BinOp {
                        result: v_sdiv_rhs,
                        ty: ty_i32,
                        op: BinOp::Sub,
                        lhs: a_tid,
                        rhs: 4,
                    },
                    AirInst::BinOp { result: v_ud, ty: ty_i32, op: BinOp::UDiv, lhs: 5, rhs: a_tid },
                    AirInst::BinOp { result: v_ur, ty: ty_i32, op: BinOp::URem, lhs: 5, rhs: a_tid },
                    AirInst::BinOp {
                        result: v_sd,
                        ty: ty_i32,
                        op: BinOp::SDiv,
                        lhs: 6,
                        rhs: v_sdiv_rhs,
                    },
                    AirInst::BinOp {
                        result: v_sr,
                        ty: ty_i32,
                        op: BinOp::SRem,
                        lhs: 6,
                        rhs: v_sdiv_rhs,
                    },
                    AirInst::BinOp { result: v_s0, ty: ty_i32, op: BinOp::Add, lhs: v_ud, rhs: v_ur },
                    AirInst::BinOp { result: v_s1, ty: ty_i32, op: BinOp::Add, lhs: v_s0, rhs: v_sd },
                    AirInst::BinOp { result: v_s2, ty: ty_i32, op: BinOp::Add, lhs: v_s1, rhs: v_sr },
                    AirInst::Call { result: Some(v_sum), ty: ty_i32, callee: 1, args: vec![v_s2] },
                    AirInst::Gep {
                        result: v_po,
                        ty: ty_ptr,
                        source_elem_ty: Some(ty_i32),
                        base: a_out,
                        indices: vec![a_tid],
                    },
                    AirInst::Store { ptr: v_po, val: v_sum, align: 4 },
                    AirInst::Br { dest: 2 },
                ],
            },
            AirBasicBlock {
                insts: vec![AirInst::Ret { val: None }],
            },
        ],
    });
    m.functions.push(AirFunction {
        name: "air.simd_sum.u.i32".to_string(),
        value_id: 1,
        func_ty: ty_sum,
        ret_ty: ty_i32,
        param_tys: vec![ty_i32],
        is_proto: true,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: Vec::new(),
        blocks: Vec::new(),
    });
    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_tid = add_md(AirMd::String("air.thread_index_in_threadgroup".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    let a0 = add_md(AirMd::Node(vec![
        Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rw), Some(m_as), Some(m_1),
    ]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_tid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let opts = CompileOptions {
        matrix_tier: SubgroupMatrixTier::Baseline,
        workgroup_size: [32, 1, 1],
        ..Default::default()
    };
    let lowered = air2_naga::lower_kernel(&m, "pred_div_rem_e2e", &opts).unwrap();
    let wgsl = to_wgsl(&lowered).unwrap();
    validate_pure_baseline_wgsl(&wgsl, "pred_div_rem_e2e");
    assert!(wgsl.contains("select(1u,") && wgsl.contains("select(1i,") && wgsl.contains("select(0i,"));

    let spv_words = air2_naga::to_spirv(&lowered).expect("to_spirv must succeed");
    let spv_bytes: Vec<u8> = spv_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let parsed_spv = naga::front::spv::parse_u8_slice(
        &spv_bytes,
        &naga::front::spv::Options {
            adjust_coordinate_space: false,
            strict_capabilities: false,
            block_ctx_dump_prefix: None,
        },
    )
    .expect("predicated div/rem SPIR-V must parse cleanly");
    let mut caps = naga::valid::Capabilities::all();
    caps.remove(naga::valid::Capabilities::MESH_SHADER);
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps)
        .validate(&parsed_spv)
        .expect("predicated div/rem SPIR-V must validate cleanly");

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(gpu) = WgpuHarness::try_new_with_subgroups(false) {
        let sentinel = 0xCAFE_BABEu32;
        let init = vec![sentinel; 32];
        let res = gpu.run_compute(
            &wgsl,
            &lowered.entry_point,
            &[(0, &u32_slice_to_bytes(&init), true)],
            [1, 1, 1],
        );
        let got = bytes_to_u32_vec(&res[&0]);

        let mut expected_sum = 0u32;
        for tid in 3..32u32 {
            let ud = 100u32 / tid;
            let ur = 100u32 % tid;
            let rhs_s = (tid as i32) - 2;
            let sd = (i32::MIN / rhs_s) as u32;
            let sr = (i32::MIN % rhs_s) as u32;
            expected_sum = expected_sum
                .wrapping_add(ud)
                .wrapping_add(ur)
                .wrapping_add(sd)
                .wrapping_add(sr);
        }
        assert_eq!(got[0], sentinel, "inactive lane 0 must stay untouched");
        assert_eq!(got[1], sentinel, "inactive lane 1 must stay untouched");
        assert_eq!(got[2], sentinel, "inactive lane 2 must stay untouched");
        for (tid, &val) in got.iter().enumerate().skip(3) {
            assert_eq!(val, expected_sum, "active lane {tid} sum mismatch");
        }
    }
}

#[test]
fn coalesced_vec4_vec2_storage_views_gpu_numerical_e2e() {
    use air2_core::air_ir::*;
    use std::collections::BTreeMap;

    let mut m = AirModule {
        types: Vec::new(),
        globals: Vec::new(),
        functions: Vec::new(),
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        sections: Vec::new(),
        target_triple: "air64-apple-macosx14.0.0".to_string(),
        data_layout: String::new(),
    };
    let mut push_ty = |t: AirType| -> TypeId {
        let id = m.types.len();
        m.types.push(t);
        id
    };
    let ty_void = push_ty(AirType::Void);
    let ty_i32 = push_ty(AirType::Int(32));
    let ty_f32 = push_ty(AirType::Float);
    let ty_v4f32 = push_ty(AirType::Vector { elem: ty_f32, len: 4 });
    let ty_v4i32 = push_ty(AirType::Vector { elem: ty_i32, len: 4 });
    let ty_v2f32 = push_ty(AirType::Vector { elem: ty_f32, len: 2 });
    let ty_ptr_v4f32 = push_ty(AirType::Pointer { pointee: Some(ty_v4f32), addr_space: 1 });
    let ty_ptr_v4i32 = push_ty(AirType::Pointer { pointee: Some(ty_v4i32), addr_space: 1 });
    let ty_ptr_v2f32 = push_ty(AirType::Pointer { pointee: Some(ty_v2f32), addr_space: 1 });
    let ty_ptr_f32 = push_ty(AirType::Pointer { pointee: Some(ty_f32), addr_space: 1 });
    let ty_fn = push_ty(AirType::Function {
        ret: ty_void,
        params: vec![
            ty_ptr_v4f32, // 0: in_v4f (read)
            ty_ptr_v4i32, // 1: in_v4i (read)
            ty_ptr_v2f32, // 2: in_v2f (read)
            ty_ptr_v4f32, // 3: out_v4f (read_write)
            ty_ptr_v4i32, // 4: out_v4i (read_write)
            ty_ptr_v2f32, // 5: out_v2f (read_write)
            ty_ptr_v4f32, // 6: mixed_buf (read_write: vec4 load + scalar f32 store -> array<u32>)
            ty_i32,       // 7: gid
        ],
        vararg: false,
    });

    m.module_values.push(AirValue { ty: ty_fn, kind: AirValueKind::Function(0) });
    for c in 0..=7u64 {
        m.module_values.push(AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(c)),
        });
    }
    let c_idx: Vec<ValueId> = (1..=8).collect();
    let c_f32_scale = m.module_values.len();
    m.module_values.push(AirValue {
        ty: ty_v4f32,
        kind: AirValueKind::Const(AirConst::Float32(1.5)),
    });
    let c_i32_bias = m.module_values.len();
    m.module_values.push(AirValue {
        ty: ty_v4i32,
        kind: AirValueKind::Const(AirConst::Int(7)),
    });
    let c_v2f_bias = m.module_values.len();
    m.module_values.push(AirValue {
        ty: ty_v2f32,
        kind: AirValueKind::Const(AirConst::Float32(0.25)),
    });

    let base = m.module_values.len();
    let mut local_values = vec![
        AirValue { ty: ty_ptr_v4f32, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_ptr_v4i32, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_ptr_v2f32, kind: AirValueKind::Arg(2) },
        AirValue { ty: ty_ptr_v4f32, kind: AirValueKind::Arg(3) },
        AirValue { ty: ty_ptr_v4i32, kind: AirValueKind::Arg(4) },
        AirValue { ty: ty_ptr_v2f32, kind: AirValueKind::Arg(5) },
        AirValue { ty: ty_ptr_v4f32, kind: AirValueKind::Arg(6) },
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(7) },
    ];
    let (a0, a1, a2, a3, a4, a5, a6, a_gid) = (
        base, base + 1, base + 2, base + 3, base + 4, base + 5, base + 6, base + 7,
    );
    let mut push_inst = |ty: TypeId| -> ValueId {
        let id = base + local_values.len();
        local_values.push(AirValue { ty, kind: AirValueKind::Inst });
        id
    };

    let p_in0 = push_inst(ty_ptr_v4f32);
    let p_out0 = push_inst(ty_ptr_v4f32);
    let v_in0 = push_inst(ty_v4f32);
    let v_res0 = push_inst(ty_v4f32);

    let p_in1 = push_inst(ty_ptr_v4i32);
    let p_out1 = push_inst(ty_ptr_v4i32);
    let v_in1 = push_inst(ty_v4i32);
    let v_res1 = push_inst(ty_v4i32);

    let p_in2 = push_inst(ty_ptr_v2f32);
    let p_out2 = push_inst(ty_ptr_v2f32);
    let v_in2 = push_inst(ty_v2f32);
    let v_res2 = push_inst(ty_v2f32);

    let p_mix_v = push_inst(ty_ptr_v4f32);
    let v_mix = push_inst(ty_v4f32);
    let v_m0 = push_inst(ty_f32);
    let v_m3 = push_inst(ty_f32);
    let v_msum = push_inst(ty_f32);
    let p_mix_f = push_inst(ty_ptr_f32);
    let p_mix_out = push_inst(ty_ptr_f32);

    let insts = vec![
        AirInst::Gep { result: p_in0, ty: ty_ptr_v4f32, source_elem_ty: Some(ty_v4f32), base: a0, indices: vec![a_gid] },
        AirInst::Gep { result: p_out0, ty: ty_ptr_v4f32, source_elem_ty: Some(ty_v4f32), base: a3, indices: vec![a_gid] },
        AirInst::Load { result: v_in0, ty: ty_v4f32, ptr: p_in0, align: 16 },
        AirInst::BinOp { result: v_res0, ty: ty_v4f32, op: BinOp::FMul, lhs: v_in0, rhs: c_f32_scale },
        AirInst::Store { ptr: p_out0, val: v_res0, align: 16 },

        AirInst::Gep { result: p_in1, ty: ty_ptr_v4i32, source_elem_ty: Some(ty_v4i32), base: a1, indices: vec![a_gid] },
        AirInst::Gep { result: p_out1, ty: ty_ptr_v4i32, source_elem_ty: Some(ty_v4i32), base: a4, indices: vec![a_gid] },
        AirInst::Load { result: v_in1, ty: ty_v4i32, ptr: p_in1, align: 16 },
        AirInst::BinOp { result: v_res1, ty: ty_v4i32, op: BinOp::Add, lhs: v_in1, rhs: c_i32_bias },
        AirInst::Store { ptr: p_out1, val: v_res1, align: 16 },

        AirInst::Gep { result: p_in2, ty: ty_ptr_v2f32, source_elem_ty: Some(ty_v2f32), base: a2, indices: vec![a_gid] },
        AirInst::Gep { result: p_out2, ty: ty_ptr_v2f32, source_elem_ty: Some(ty_v2f32), base: a5, indices: vec![a_gid] },
        AirInst::Load { result: v_in2, ty: ty_v2f32, ptr: p_in2, align: 8 },
        AirInst::BinOp { result: v_res2, ty: ty_v2f32, op: BinOp::FAdd, lhs: v_in2, rhs: c_v2f_bias },
        AirInst::Store { ptr: p_out2, val: v_res2, align: 8 },

        AirInst::Gep { result: p_mix_v, ty: ty_ptr_v4f32, source_elem_ty: Some(ty_v4f32), base: a6, indices: vec![a_gid] },
        AirInst::Load { result: v_mix, ty: ty_v4f32, ptr: p_mix_v, align: 16 },
        AirInst::ExtractElement { result: v_m0, ty: ty_f32, vec: v_mix, index: c_idx[0] },
        AirInst::ExtractElement { result: v_m3, ty: ty_f32, vec: v_mix, index: c_idx[3] },
        AirInst::BinOp { result: v_msum, ty: ty_f32, op: BinOp::FAdd, lhs: v_m0, rhs: v_m3 },
        AirInst::Cast { result: p_mix_f, ty: ty_ptr_f32, op: CastOp::BitCast, operand: p_mix_v },
        AirInst::Gep { result: p_mix_out, ty: ty_ptr_f32, source_elem_ty: Some(ty_f32), base: p_mix_f, indices: vec![c_idx[1]] },
        AirInst::Store { ptr: p_mix_out, val: v_msum, align: 4 },
        AirInst::Ret { val: None },
    ];

    m.functions.push(AirFunction {
        name: "coalesced_vec_views_e2e".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![
            ty_ptr_v4f32, ty_ptr_v4i32, ty_ptr_v2f32, ty_ptr_v4f32, ty_ptr_v4i32, ty_ptr_v2f32,
            ty_ptr_v4f32, ty_i32,
        ],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values,
        blocks: vec![AirBasicBlock { insts }],
    });

    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let m_nums: Vec<MdId> = c_idx
        .iter()
        .map(|&v| add_md(AirMd::Value { ty: ty_i32, val: v }))
        .collect();
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_ro = add_md(AirMd::String("air.read".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_gid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    let mut arg_mds = Vec::new();
    for i in 0..7usize {
        let access = if i < 3 { m_ro } else { m_rw };
        let a = add_md(AirMd::Node(vec![
            Some(m_nums[i]), Some(m_buf), Some(m_loc), Some(m_nums[i]), Some(access), Some(m_as), Some(m_nums[1]),
        ]));
        arg_mds.push(Some(a));
    }
    arg_mds.push(Some(add_md(AirMd::Node(vec![Some(m_nums[7]), Some(m_gid)]))));
    let args_md = add_md(AirMd::Node(arg_mds));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let opts = CompileOptions {
        workgroup_size: [16, 1, 1],
        ..Default::default()
    };
    let lowered = air2_naga::lower_kernel(&m, "coalesced_vec_views_e2e", &opts).unwrap();
    let wgsl = to_wgsl(&lowered).unwrap();
    validate_pure_baseline_wgsl(&wgsl, "coalesced_vec_views_e2e");
    assert!(wgsl.contains("buf_0_: array<vec4<u32>>"), "buf_0 should be vec4<u32>:\n{wgsl}");
    assert!(wgsl.contains("buf_1_: array<vec4<u32>>"), "buf_1 should be vec4<u32>:\n{wgsl}");
    assert!(wgsl.contains("buf_2_: array<vec2<u32>>"), "buf_2 should be vec2<u32>:\n{wgsl}");
    assert!(wgsl.contains("buf_3_: array<vec4<u32>>"), "buf_3 should be vec4<u32>:\n{wgsl}");
    assert!(wgsl.contains("buf_4_: array<vec4<u32>>"), "buf_4 should be vec4<u32>:\n{wgsl}");
    assert!(wgsl.contains("buf_5_: array<vec2<u32>>"), "buf_5 should be vec2<u32>:\n{wgsl}");
    assert!(wgsl.contains("buf_6_: array<u32>"), "buf_6 (mixed) must stay array<u32>:\n{wgsl}");

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(gpu) = WgpuHarness::try_new_with_subgroups(false) {
        let n = 16usize;
        let in_v4f: Vec<f32> = (0..n * 4).map(|i| (i as f32) * 0.5 - 10.0).collect();
        let in_v4i: Vec<u32> = (0..n * 4).map(|i| ((i as i32) * 3 - 20) as u32).collect();
        let in_v2f: Vec<f32> = (0..n * 2).map(|i| (i as f32) * 0.75 + 1.0).collect();
        let out_v4f = vec![0.0f32; n * 4];
        let out_v4i = vec![0u32; n * 4];
        let out_v2f = vec![0.0f32; n * 2];
        let mixed_init: Vec<f32> = (0..n * 4).map(|i| (i as f32) + 0.5).collect();

        let res = gpu.run_compute(
            &wgsl,
            &lowered.entry_point,
            &[
                (0, &f32_slice_to_bytes(&in_v4f), false),
                (1, &u32_slice_to_bytes(&in_v4i), false),
                (2, &f32_slice_to_bytes(&in_v2f), false),
                (3, &f32_slice_to_bytes(&out_v4f), true),
                (4, &u32_slice_to_bytes(&out_v4i), true),
                (5, &f32_slice_to_bytes(&out_v2f), true),
                (6, &f32_slice_to_bytes(&mixed_init), true),
            ],
            [1, 1, 1],
        );

        let got_v4f = bytes_to_f32_vec(&res[&3]);
        for i in 0..n * 4 {
            assert_eq!(got_v4f[i], in_v4f[i] * 1.5, "vec4<f32> lane {i} mismatch");
        }
        let got_v4i = bytes_to_u32_vec(&res[&4]);
        for i in 0..n * 4 {
            assert_eq!(
                got_v4i[i],
                in_v4i[i].wrapping_add(7),
                "vec4<i32> lane {i} mismatch"
            );
        }
        let got_v2f = bytes_to_f32_vec(&res[&5]);
        for i in 0..n * 2 {
            assert_eq!(got_v2f[i], in_v2f[i] + 0.25, "vec2<f32> lane {i} mismatch");
        }
        let got_mix = bytes_to_f32_vec(&res[&6]);
        for t in 0..n {
            let base_i = t * 4;
            assert_eq!(got_mix[base_i], mixed_init[base_i], "mixed lane {t}.0");
            assert_eq!(
                got_mix[base_i + 1],
                mixed_init[base_i] + mixed_init[base_i + 3],
                "mixed lane {t}.1"
            );
            assert_eq!(got_mix[base_i + 2], mixed_init[base_i + 2], "mixed lane {t}.2");
            assert_eq!(got_mix[base_i + 3], mixed_init[base_i + 3], "mixed lane {t}.3");
        }
    }
}

#[test]
fn test_trig_pi_intrinsics_e2e() {
    use air2_core::air_ir::*;
    use air2_naga::to_spirv;
    use std::collections::BTreeMap;

    let mut m = AirModule {
        types: Vec::new(),
        globals: Vec::new(),
        functions: Vec::new(),
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        sections: Vec::new(),
        target_triple: "air64-apple-macosx14.0.0".to_string(),
        data_layout: String::new(),
    };
    let mut push_ty = |t: AirType| -> TypeId {
        let id = m.types.len();
        m.types.push(t);
        id
    };
    let ty_void = push_ty(AirType::Void);
    let ty_f32 = push_ty(AirType::Float);
    let ty_i32 = push_ty(AirType::Int(32));
    let ty_ptr_f32 = push_ty(AirType::Pointer { pointee: Some(ty_f32), addr_space: 1 });
    let ty_unary_f32 = push_ty(AirType::Function { ret: ty_f32, params: vec![ty_f32], vararg: false });
    let ty_fn = push_ty(AirType::Function {
        ret: ty_void,
        params: vec![ty_ptr_f32, ty_ptr_f32, ty_i32],
        vararg: false,
    });

    let intrs = [
        "air.fast_sinpi.f32",
        "air.cospi.f32",
        "air.tanpi.f32",
        "air.asinpi.f32",
        "air.acospi.f32",
        "air.atanpi.f32",
    ];
    m.module_values.push(AirValue { ty: ty_fn, kind: AirValueKind::Function(0) });
    for (idx, name) in intrs.iter().enumerate() {
        let vid = idx + 1;
        m.module_values.push(AirValue { ty: ty_unary_f32, kind: AirValueKind::Function(vid) });
        m.functions.push(AirFunction {
            name: (*name).to_string(),
            value_id: vid,
            func_ty: ty_unary_f32,
            ret_ty: ty_f32,
            param_tys: vec![ty_f32],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: 0,
            local_values: vec![],
            blocks: vec![],
        });
    }

    let c_idx: Vec<ValueId> = (0..=6u64)
        .map(|k| {
            let id = m.module_values.len();
            m.module_values.push(AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(k)),
            });
            id
        })
        .collect();
    let base = m.module_values.len();
    let mut local_values = vec![
        AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
    ];
    let (a_in, a_out) = (base, base + 1);
    let mut push_inst = |ty: TypeId| -> ValueId {
        let id = base + local_values.len();
        local_values.push(AirValue { ty, kind: AirValueKind::Inst });
        id
    };
    let p_in = push_inst(ty_ptr_f32);
    let v_x = push_inst(ty_f32);
    let mut insts = vec![
        AirInst::Gep { result: p_in, ty: ty_ptr_f32, source_elem_ty: Some(ty_f32), base: a_in, indices: vec![c_idx[0]] },
        AirInst::Load { result: v_x, ty: ty_f32, ptr: p_in, align: 4 },
    ];
    for (i, &idx_val) in c_idx.iter().enumerate().take(intrs.len()) {
        let res = push_inst(ty_f32);
        let dst = push_inst(ty_ptr_f32);
        insts.push(AirInst::Call {
            result: Some(res),
            ty: ty_f32,
            callee: i + 1,
            args: vec![v_x],
        });
        insts.push(AirInst::Gep {
            result: dst,
            ty: ty_ptr_f32,
            source_elem_ty: Some(ty_f32),
            base: a_out,
            indices: vec![idx_val],
        });
        insts.push(AirInst::Store { ptr: dst, val: res, align: 4 });
    }
    insts.push(AirInst::Ret { val: None });

    m.functions.insert(
        0,
        AirFunction {
            name: "trig_pi_e2e".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_f32, ty_ptr_f32, ty_i32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values,
            blocks: vec![AirBasicBlock { insts }],
        },
    );

    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: c_idx[0] });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: c_idx[1] });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: c_idx[2] });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_ro = add_md(AirMd::String("air.read".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_gid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_ro), Some(m_as), Some(m_1)]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_rw), Some(m_as), Some(m_1)]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_gid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let opts = CompileOptions { workgroup_size: [1, 1, 1], ..Default::default() };
    let lowered = air2_naga::lower_kernel(&m, "trig_pi_e2e", &opts).unwrap();
    let wgsl = to_wgsl(&lowered).unwrap();
    validate_pure_baseline_wgsl(&wgsl, "trig_pi_e2e");
    let spv = to_spirv(&lowered).unwrap();
    assert!(!spv.is_empty());

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(gpu) = WgpuHarness::try_new_with_subgroups(false) {
        let x = 0.25f32;
        let out = vec![0.0f32; 6];
        let res = gpu.run_compute(
            &wgsl,
            &lowered.entry_point,
            &[(0, &f32_slice_to_bytes(&[x]), false), (1, &f32_slice_to_bytes(&out), true)],
            [1, 1, 1],
        );
        let got = bytes_to_f32_vec(&res[&1]);
        let expected = [
            (x * std::f32::consts::PI).sin(),
            (x * std::f32::consts::PI).cos(),
            (x * std::f32::consts::PI).tan(),
            x.asin() / std::f32::consts::PI,
            x.acos() / std::f32::consts::PI,
            x.atan() / std::f32::consts::PI,
        ];
        for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!((g - e).abs() < 1e-4, "trig_pi[{i}] got={g} expected={e}");
        }
    }
}
