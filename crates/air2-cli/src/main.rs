// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! `air2` command-line compiler, inspector, archive extractor, and benchmark utility.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use air2_core::{
    extract_native_binary, fn_type_name, unwrap_bitcode_slice, GpuArch, MetallibArchive,
    TargetCaps, TargetProfile, METALLIB_FN_COMPUTE,
};
use air2_naga::CompileOptions;

fn print_usage() {
    eprintln!(
        "air2 - Apple AIR (.metallib) and MTLBinaryArchive compiler\n\n\
         USAGE:\n\
         \x20 air2 inspect <file.metallib>\n\
         \x20 air2 compile <file> --kernel <name> --target <spirv|wgsl> [OPTIONS]\n\
         \x20 air2 extract-archive <file> [--arch <any|g13|g14|g15|g16|g17|g18>] -o <out>\n\
         \x20 air2 bench <file.metallib> [--iterations N] [--target <parse|wgsl|spirv|all>] [--profile <name>]\n\n\
         COMPILE OPTIONS:\n\
         \x20 --kernel <name>          Compute kernel entry point name (required)\n\
         \x20 --target <spirv|wgsl>    Target shader format (default: spirv)\n\
         \x20 --profile <name>         Preset: vulkan, hikari-g18, mali, v3d, webgpu\n\
         \x20 --spec-id-base <N>       Override LocalSizeId SpecId base (default: profile value)\n\
         \x20 --coop-matrix            Enable both FP16 and FP32 8x8 SPV_KHR_cooperative_matrix\n\
         \x20 --coop-matrix-fp16       Enable FP16 8x8 SPV_KHR_cooperative_matrix\n\
         \x20 --coop-matrix-fp32       Enable FP32 8x8 SPV_KHR_cooperative_matrix\n\
         \x20 --workgroup <X,Y,Z>      Static workgroup size for WGSL output (default: 64,1,1)\n\
         \x20 -o, --output <path>      Output file path\n"
    );
}

fn parse_workgroup(s: &str) -> Result<[u32; 3], String> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 3 {
        return Err(format!("expected X,Y,Z for --workgroup, got '{s}'"));
    }
    let x = parts[0]
        .trim()
        .parse::<u32>()
        .map_err(|_| format!("invalid workgroup X in '{s}'"))?;
    let y = parts[1]
        .trim()
        .parse::<u32>()
        .map_err(|_| format!("invalid workgroup Y in '{s}'"))?;
    let z = parts[2]
        .trim()
        .parse::<u32>()
        .map_err(|_| format!("invalid workgroup Z in '{s}'"))?;
    if x == 0 || y == 0 || z == 0 {
        return Err("workgroup dimensions must be positive".to_string());
    }
    Ok([x, y, z])
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    if args.len() != 1 {
        return Err("usage: air2 inspect <file.metallib>".to_string());
    }
    let data = fs::read(&args[0]).map_err(|e| format!("failed to read '{}': {e}", args[0]))?;
    let archive = MetallibArchive::parse(&data).map_err(|e| e.to_string())?;
    println!(
        "{:<8} {:<10} {:<10} NAME",
        "INDEX", "TYPE", "BITCODE_B"
    );
    for (idx, f) in archive.functions.iter().enumerate() {
        println!(
            "{:<8} {:<10} {:<10} {}",
            idx,
            fn_type_name(f.fn_type),
            f.bitcode.len(),
            f.name
        );
    }
    println!(
        "total={} compute={}",
        archive.functions.len(),
        archive.compute_names().len()
    );
    Ok(())
}

fn cmd_compile(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: air2 compile <file> --kernel <name> --target <spirv|wgsl> [OPTIONS]"
                .to_string(),
        );
    }
    let mut input_path: Option<PathBuf> = None;
    let mut kernel_name: Option<String> = None;
    let mut target = "spirv".to_string();
    let mut profile: Option<TargetProfile> = None;
    let mut spec_id_base: Option<u32> = None;
    let mut coop_fp16 = false;
    let mut coop_fp32 = false;
    let mut workgroup = [64u32, 1, 1];
    let mut output_path: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--kernel" | "-k" => {
                i += 1;
                kernel_name = Some(
                    args.get(i)
                        .ok_or_else(|| "missing value for --kernel".to_string())?
                        .clone(),
                );
            }
            "--target" | "-t" => {
                i += 1;
                target = args
                    .get(i)
                    .ok_or_else(|| "missing value for --target".to_string())?
                    .to_ascii_lowercase();
            }
            "--profile" | "-p" => {
                i += 1;
                let pname = args
                    .get(i)
                    .ok_or_else(|| "missing value for --profile".to_string())?;
                profile = Some(
                    TargetProfile::from_name(pname)
                        .ok_or_else(|| format!("unknown profile '{pname}'"))?,
                );
            }
            "--spec-id-base" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| "missing value for --spec-id-base".to_string())?;
                spec_id_base = Some(
                    s.parse::<u32>()
                        .map_err(|_| format!("invalid --spec-id-base '{s}'"))?,
                );
            }
            "--coop-matrix" => {
                coop_fp16 = true;
                coop_fp32 = true;
            }
            "--coop-matrix-fp16" => {
                coop_fp16 = true;
            }
            "--coop-matrix-fp32" => {
                coop_fp32 = true;
            }
            "--workgroup" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| "missing value for --workgroup".to_string())?;
                workgroup = parse_workgroup(s)?;
            }
            "-o" | "--output" => {
                i += 1;
                output_path = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "missing value for --output".to_string())?,
                ));
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unknown option '{flag}'"));
            }
            pos => {
                if input_path.is_some() {
                    return Err(format!("unexpected positional argument '{pos}'"));
                }
                input_path = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let in_path = input_path.ok_or_else(|| "missing input file path".to_string())?;
    let kname = kernel_name.ok_or_else(|| "missing required --kernel <name>".to_string())?;
    let data = fs::read(&in_path)
        .map_err(|e| format!("failed to read '{}': {e}", in_path.display()))?;

    let eff_profile = profile.unwrap_or(if target == "wgsl" {
        TargetProfile::WebGpu
    } else {
        TargetProfile::VulkanGeneric
    });
    let mut caps = TargetCaps::from_profile(eff_profile);
    if let Some(base) = spec_id_base {
        caps.local_size_spec_id_base = base;
    }
    if coop_fp16 {
        caps.has_coop_matrix_fp16_8x8 = true;
    }
    if coop_fp32 {
        caps.has_coop_matrix_fp32_8x8 = true;
    }
    caps.validate().map_err(|e| e.to_string())?;

    let is_raw_bc = unwrap_bitcode_slice(&data).is_ok();

    match target.as_str() {
        "spirv" | "spv" => {
            #[cfg(feature = "llvm")]
            {
                let compiled = if is_raw_bc {
                    air2_llvm::compile_bitcode_to_spirv(&data, &kname, &caps)
                } else {
                    air2_llvm::compile_metallib_to_spirv(&data, &kname, &caps)
                }
                .map_err(|e| e.to_string())?;
                let bytes = compiled.to_bytes();
                let out_p = output_path.ok_or_else(|| {
                    "binary SPIR-V output requires -o <output.spv>".to_string()
                })?;
                fs::write(&out_p, &bytes)
                    .map_err(|e| format!("failed to write '{}': {e}", out_p.display()))?;
                println!(
                    "compiled '{}' -> {} ({} bytes, {} words, bindings=0x{:x}, readonly=0x{:x}, spec_id_base={})",
                    kname,
                    out_p.display(),
                    bytes.len(),
                    compiled.words.len(),
                    compiled.binding_mask,
                    compiled.readonly_mask,
                    caps.effective_local_size_spec_id_base()
                );
                Ok(())
            }
            #[cfg(not(feature = "llvm"))]
            {
                let _ = is_raw_bc;
                Err("air2 was built without the llvm SPIR-V backend feature".to_string())
            }
        }
        "wgsl" => {
            let opts = CompileOptions {
                workgroup_size: workgroup,
                ..Default::default()
            };
            let compiled = if is_raw_bc {
                air2_naga::compile_bitcode_kernel_to_wgsl(&data, &kname, &opts)
            } else {
                air2_naga::compile_metallib_kernel_to_wgsl(&data, &kname, &opts)
            }
            .map_err(|e| e.to_string())?;
            if let Some(out_p) = output_path {
                fs::write(&out_p, compiled.wgsl.as_bytes())
                    .map_err(|e| format!("failed to write '{}': {e}", out_p.display()))?;
                println!(
                    "compiled '{}' -> {} ({} bytes WGSL, bindings=0x{:x}, readonly=0x{:x})",
                    kname,
                    out_p.display(),
                    compiled.wgsl.len(),
                    compiled.binding_mask(),
                    compiled.readonly_mask()
                );
            } else {
                print!("{}", compiled.wgsl);
            }
            Ok(())
        }
        other => Err(format!("unsupported --target '{other}' (expected spirv or wgsl)")),
    }
}

fn cmd_extract_archive(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: air2 extract-archive <file> [--arch <any|g13..g18>] -o <out>".to_string(),
        );
    }
    let mut input_path: Option<PathBuf> = None;
    let mut arch = GpuArch::Any;
    let mut output_path: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--arch" => {
                i += 1;
                let a = args
                    .get(i)
                    .ok_or_else(|| "missing value for --arch".to_string())?;
                arch = GpuArch::from_name(a).ok_or_else(|| format!("unknown --arch '{a}'"))?;
            }
            "-o" | "--output" => {
                i += 1;
                output_path = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "missing value for --output".to_string())?,
                ));
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unknown option '{flag}'"));
            }
            pos => {
                if input_path.is_some() {
                    return Err(format!("unexpected positional argument '{pos}'"));
                }
                input_path = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let in_path = input_path.ok_or_else(|| "missing archive input path".to_string())?;
    let out_path = output_path.ok_or_else(|| "missing required -o <output>".to_string())?;
    let data = fs::read(&in_path)
        .map_err(|e| format!("failed to read '{}': {e}", in_path.display()))?;
    let extracted = extract_native_binary(&data, arch).map_err(|e| e.to_string())?;
    fs::write(&out_path, &extracted.code)
        .map_err(|e| format!("failed to write '{}': {e}", out_path.display()))?;
    println!(
        "extracted {} bytes -> {} (arch={}, cputype=0x{:08x}, cpusubtype=0x{:04x}, preamble_stripped={}, macho_offset=0x{:x})",
        extracted.code.len(),
        out_path.display(),
        extracted.arch.map_or("unknown", GpuArch::as_str),
        extracted.cputype,
        extracted.cpusubtype,
        extracted.preamble_stripped,
        extracted.macho_offset
    );
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: air2 bench <file.metallib> [--iterations N] [--target parse|wgsl|spirv|all]"
                .to_string(),
        );
    }
    let mut input_path: Option<PathBuf> = None;
    let mut iterations: usize = 20;
    let mut mode = "all".to_string();
    let mut profile = TargetProfile::VulkanGeneric;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--iterations" | "-n" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| "missing value for --iterations".to_string())?;
                iterations = s
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --iterations '{s}'"))?;
                if iterations == 0 {
                    return Err("--iterations must be >= 1".to_string());
                }
            }
            "--target" | "-t" => {
                i += 1;
                mode = args
                    .get(i)
                    .ok_or_else(|| "missing value for --target".to_string())?
                    .to_ascii_lowercase();
            }
            "--profile" | "-p" => {
                i += 1;
                let pname = args
                    .get(i)
                    .ok_or_else(|| "missing value for --profile".to_string())?;
                profile = TargetProfile::from_name(pname)
                    .ok_or_else(|| format!("unknown profile '{pname}'"))?;
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unknown option '{flag}'"));
            }
            pos => {
                if input_path.is_some() {
                    return Err(format!("unexpected positional argument '{pos}'"));
                }
                input_path = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let in_path = input_path.ok_or_else(|| "missing metallib path".to_string())?;
    let data = fs::read(&in_path)
        .map_err(|e| format!("failed to read '{}': {e}", in_path.display()))?;
    let archive = MetallibArchive::parse(&data).map_err(|e| e.to_string())?;
    let compute_funcs: Vec<_> = archive
        .functions
        .iter()
        .filter(|f| f.fn_type == METALLIB_FN_COMPUTE)
        .copied()
        .collect();
    if compute_funcs.is_empty() {
        return Err("metallib contains no compute kernels".to_string());
    }

    println!(
        "air2 bench: {} ({} compute kernels, {} iterations)",
        in_path.display(),
        compute_funcs.len(),
        iterations
    );

    if mode == "parse" || mode == "all" {
        let t0 = Instant::now();
        let mut parsed_total = 0usize;
        for _ in 0..iterations {
            let a = MetallibArchive::parse(&data).map_err(|e| e.to_string())?;
            for f in &a.functions {
                if f.fn_type != METALLIB_FN_COMPUTE {
                    continue;
                }
                let raw = unwrap_bitcode_slice(f.bitcode).map_err(|e| e.to_string())?;
                let _m = air2_core::bitcode::parse_bitcode(raw).map_err(|e| e.to_string())?;
                parsed_total += 1;
            }
        }
        let secs = t0.elapsed().as_secs_f64();
        let kps = (parsed_total as f64) / secs.max(1e-9);
        println!(
            "  [parse]  {:6} kernels in {:7.2} ms  ({:8.1} kernels/s)",
            parsed_total,
            secs * 1000.0,
            kps
        );
    }

    if mode == "wgsl" || mode == "all" {
        let opts = CompileOptions::default();
        let t0 = Instant::now();
        let mut ok_count = 0usize;
        let mut total_bytes = 0usize;
        for _ in 0..iterations {
            for f in &compute_funcs {
                if let Ok(res) = air2_naga::compile_bitcode_kernel_to_wgsl(f.bitcode, f.name, &opts)
                {
                    ok_count += 1;
                    total_bytes += res.wgsl.len();
                }
            }
        }
        let secs = t0.elapsed().as_secs_f64();
        let kps = (ok_count as f64) / secs.max(1e-9);
        println!(
            "  [wgsl]   {:6} kernels in {:7.2} ms  ({:8.1} kernels/s, {} B emitted)",
            ok_count,
            secs * 1000.0,
            kps,
            total_bytes
        );
    }

    if mode == "spirv" || mode == "all" {
        #[cfg(feature = "llvm")]
        {
            let caps = TargetCaps::from_profile(profile);
            let t0 = Instant::now();
            let mut ok_count = 0usize;
            let mut total_bytes = 0usize;
            for _ in 0..iterations {
                for f in &compute_funcs {
                    if let Ok(res) = air2_llvm::compile_bitcode_to_spirv(f.bitcode, f.name, &caps) {
                        ok_count += 1;
                        total_bytes += res.words.len() * 4;
                    }
                }
            }
            let secs = t0.elapsed().as_secs_f64();
            let kps = (ok_count as f64) / secs.max(1e-9);
            println!(
                "  [spirv]  {:6} kernels in {:7.2} ms  ({:8.1} kernels/s, {} B emitted, profile={})",
                ok_count,
                secs * 1000.0,
                kps,
                total_bytes,
                profile.as_str()
            );
        }
        #[cfg(not(feature = "llvm"))]
        {
            let _ = profile;
            println!("  [spirv]  skipped (built without llvm feature)");
        }
    }

    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return ExitCode::SUCCESS;
    }

    let res = match args[0].as_str() {
        "inspect" => cmd_inspect(&args[1..]),
        "compile" => cmd_compile(&args[1..]),
        "extract-archive" => cmd_extract_archive(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        other => Err(format!("unknown subcommand '{other}' (run `air2 --help`)")),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
