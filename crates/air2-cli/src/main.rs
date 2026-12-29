// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! `air2` command-line compiler, inspector, archive extractor, and benchmark utility.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use air2_cache::{
    hash_input_bytes, resolve_cache_config_from_env, CacheConfig, CacheMode, DiskCache,
};
use air2_core::{
    extract_metallib_subset_with_spec, extract_native_binary, fn_type_name, unwrap_bitcode_slice,
    FunctionConstantValue, GpuArch, MetallibArchive, SubgroupMatrixTier, SubsetSpec, TargetCaps,
    TargetProfile, INPUT_AIR_BITCODE, INPUT_METALLIB, MAX_FC_SPEC_ID, MAX_IMMEDIATE_BYTES,
    METALLIB_FN_COMPUTE, TARGET_AIRN, TARGET_SPIRV, TARGET_SPIRV_BDA, TARGET_WGSL,
};
use air2_naga::CompileOptions;

const DEF_WG_SIZE: [u32; 3] = [64, 1, 1];

fn print_usage() {
    eprintln!(
        "air2 - Apple AIR (.metallib) and MTLBinaryArchive compiler\n\n\
         USAGE:\n\
         \x20 air2 inspect <file.metallib>\n\
         \x20 air2 compile <file> --kernel <name> --target <spirv|spirv-bda|airn|wgsl> [OPTIONS]\n\
         \x20 air2 subset <in.metallib> [--kernels-file <list.txt>] [--kernel <name>...] [--match <pat>...] -o <out.metallib>\n\
         \x20 air2 extract-archive <file> [--arch <any|g13|g14|g15|g16|g17|g18>] -o <out>\n\
         \x20 air2 bench <file.metallib> [--iterations N] [--target <parse|wgsl|spirv|all>] [--profile <name>] [--air-cache=off|ro|rw] [--air-cache-dir <dir>]\n\n\
         COMPILE OPTIONS:\n\
         \x20 --kernel, --function <name>      Shader entry point name (compute, vertex, or fragment; required)\n\
         \x20 --target <spirv|spirv-bda|airn|wgsl> Target shader format (default: spirv)\n\
         \x20 --profile <name>                 Preset: vulkan, hikari-g18, mali, v3d, webgpu\n\
         \x20 --spec-id-base <N>               Override LocalSizeId SpecId base (default: profile value)\n\
         \x20 --coop-matrix                    Enable both FP16 and FP32 8x8 SPV_KHR_cooperative_matrix\n\
         \x20 --coop-matrix-fp16               Enable FP16 8x8 SPV_KHR_cooperative_matrix\n\
         \x20 --coop-matrix-fp32               Enable FP32 8x8 SPV_KHR_cooperative_matrix\n\
         \x20 --wgsl-matrix-tier <tier>        WGSL simdgroup_matrix_8x8 tier: auto|subgroup-matrix|subgroups|baseline\n\
         \x20 --fc <id>=<val>                  Bind Metal [[function_constant(id)]] (repeatable; bool/int/float)\n\
         \x20 --workgroup <X,Y,Z>              Static workgroup size for WGSL output (default: 64,1,1)\n\
         \x20 --max-immediate-bytes <N>        Opt-in small constant buffer PushConstant/immediate cap (0..=256)\n\
         \x20 --air-cache=off|ro|rw            Persistent compilation cache mode (default: off unless KIDO_AIR_CACHE*)\n\
         \x20 --air-cache-dir <dir>            Persistent compilation cache directory\n\
         \x20 -o, --output <path>              Output file path\n\n\
         SUBSET OPTIONS:\n\
         \x20 --kernels-file <list.txt>        File with one kernel name per line (# comments allowed)\n\
         \x20 --kernel <name>                  Include exact kernel name (repeatable)\n\
         \x20 --match <pattern>                Include kernels matching prefix or */? wildcard (repeatable)\n\
         \x20 --compute-only                   Restrict matches to compute kernels\n\
         \x20 --strip-reflection               Strip optional RLST/RFLT reflection payload\n\
         \x20 --allow-missing                  Warn instead of failing if an exact kernel name is absent\n\
         \x20 -o, --output <path>              Output subset .metallib path (required)\n"
    );
}

fn parse_fc_binding(s: &str) -> Result<(u32, FunctionConstantValue), String> {
    let (id_str, val_str) = s
        .split_once('=')
        .ok_or_else(|| format!("expected <id>=<val> for --fc, got '{s}'"))?;
    let id = id_str
        .trim()
        .parse::<u32>()
        .map_err(|_| format!("invalid function constant id in '{s}'"))?;
    if id > MAX_FC_SPEC_ID {
        return Err(format!("function constant id {id} exceeds {MAX_FC_SPEC_ID}"));
    }
    let v = val_str.trim();
    let fcv = if let Some(rest) = v.strip_prefix("bool:") {
        match rest.to_ascii_lowercase().as_str() {
            "true" | "1" => FunctionConstantValue::Bool(true),
            "false" | "0" => FunctionConstantValue::Bool(false),
            _ => return Err(format!("invalid bool function constant '{v}'")),
        }
    } else if let Some(rest) = v.strip_prefix("u32:") {
        FunctionConstantValue::U32(
            rest.parse::<u32>()
                .map_err(|_| format!("invalid u32 function constant '{v}'"))?,
        )
    } else if let Some(rest) = v.strip_prefix("i32:") {
        FunctionConstantValue::I32(
            rest.parse::<i32>()
                .map_err(|_| format!("invalid i32 function constant '{v}'"))?,
        )
    } else if let Some(rest) = v.strip_prefix("f32:") {
        FunctionConstantValue::F32(
            rest.parse::<f32>()
                .map_err(|_| format!("invalid f32 function constant '{v}'"))?,
        )
    } else if v.eq_ignore_ascii_case("true") {
        FunctionConstantValue::Bool(true)
    } else if v.eq_ignore_ascii_case("false") {
        FunctionConstantValue::Bool(false)
    } else if v.contains('.') || v.contains('e') || v.contains('E') {
        FunctionConstantValue::F32(
            v.parse::<f32>()
                .map_err(|_| format!("invalid float function constant '{v}'"))?,
        )
    } else if v.starts_with('-') {
        FunctionConstantValue::I32(
            v.parse::<i32>()
                .map_err(|_| format!("invalid signed int function constant '{v}'"))?,
        )
    } else {
        FunctionConstantValue::U32(
            v.parse::<u32>()
                .map_err(|_| format!("invalid uint function constant '{v}'"))?,
        )
    };
    Ok((id, fcv))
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
        "total={} compute={} vertex={} fragment={}",
        archive.functions.len(),
        archive.compute_names().len(),
        archive.vertex_names().len(),
        archive.fragment_names().len()
    );
    Ok(())
}

fn parse_cache_dir_arg(raw: &str) -> Result<String, String> {
    if raw.is_empty() {
        return Err("missing value for --air-cache-dir".to_string());
    }
    if matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "none" | "0" | "off" | "false" | "disabled"
    ) {
        return Ok(raw.to_string());
    }
    let p = Path::new(raw);
    if p.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!(
            "unsafe --air-cache-dir '{raw}': path must not contain '..'"
        ));
    }
    if p.is_absolute() {
        return Ok(raw.to_string());
    }
    let cwd = env::current_dir().map_err(|e| format!("failed to resolve cwd: {e}"))?;
    Ok(cwd.join(p).to_string_lossy().into_owned())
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
    let mut wgsl_matrix_tier = SubgroupMatrixTier::Auto;
    let mut function_constants = std::collections::BTreeMap::new();
    let mut workgroup = DEF_WG_SIZE;
    let mut max_immediate_bytes = 0u32;
    let mut output_path: Option<PathBuf> = None;
    let mut cache_mode: Option<CacheMode> = None;
    let mut cache_dir: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--kernel" | "--function" | "-k" => {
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
            "--wgsl-matrix-tier" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| "missing value for --wgsl-matrix-tier".to_string())?;
                wgsl_matrix_tier = SubgroupMatrixTier::from_name(s).ok_or_else(|| {
                    format!(
                        "unknown --wgsl-matrix-tier '{s}' (expected auto|subgroup-matrix|subgroups|baseline)"
                    )
                })?;
            }
            "--fc" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| "missing value for --fc".to_string())?;
                let (id, val) = parse_fc_binding(s)?;
                function_constants.insert(id, val);
            }
            "--workgroup" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| "missing value for --workgroup".to_string())?;
                workgroup = parse_workgroup(s)?;
            }
            "--max-immediate-bytes" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| "missing value for --max-immediate-bytes".to_string())?;
                let val = s
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --max-immediate-bytes '{s}'"))?;
                if val > MAX_IMMEDIATE_BYTES {
                    return Err(format!(
                        "--max-immediate-bytes {val} exceeds {MAX_IMMEDIATE_BYTES}"
                    ));
                }
                max_immediate_bytes = val;
            }
            "--air-cache" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| "missing value for --air-cache".to_string())?;
                cache_mode = Some(
                    CacheMode::parse_str(s)
                        .ok_or_else(|| format!("invalid --air-cache '{s}' (expected off|ro|rw)"))?,
                );
            }
            flag if flag.starts_with("--air-cache=") => {
                let s = &flag["--air-cache=".len()..];
                cache_mode = Some(
                    CacheMode::parse_str(s)
                        .ok_or_else(|| format!("invalid --air-cache '{s}' (expected off|ro|rw)"))?,
                );
            }
            "--air-cache-dir" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| "missing value for --air-cache-dir".to_string())?;
                cache_dir = Some(parse_cache_dir_arg(s)?);
            }
            flag if flag.starts_with("--air-cache-dir=") => {
                let s = &flag["--air-cache-dir=".len()..];
                cache_dir = Some(parse_cache_dir_arg(s)?);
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

    let target_id = match target.as_str() {
        "spirv" | "spv" => TARGET_SPIRV,
        "wgsl" => TARGET_WGSL,
        "spirv-bda" | "spv-bda" => TARGET_SPIRV_BDA,
        "airn" => TARGET_AIRN,
        other => {
            return Err(format!(
                "unsupported --target '{other}' (expected spirv, spirv-bda, airn, or wgsl)"
            ));
        }
    };
    if target_id != TARGET_WGSL && output_path.is_none() {
        return Err(format!("binary {target} output requires -o <output>"));
    }

    let eff_profile = profile.unwrap_or(if target_id == TARGET_WGSL {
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
    caps.max_immediate_bytes = max_immediate_bytes;
    if target_id == TARGET_WGSL {
        caps.wgsl_matrix_tier = match wgsl_matrix_tier {
            SubgroupMatrixTier::Auto if coop_fp16 || coop_fp32 => {
                SubgroupMatrixTier::SubgroupMatrix
            }
            other => other,
        };
    }
    caps.validate().map_err(|e| e.to_string())?;

    let input_format = if unwrap_bitcode_slice(&data).is_ok() {
        INPUT_AIR_BITCODE
    } else {
        INPUT_METALLIB
    };

    let cache_cfg = resolve_cache_config_from_env(cache_mode, cache_dir.as_deref())
        .map_err(|e| e.to_string())?;
    let disk_cache = DiskCache::open_or_bypass(cache_cfg);

    let outcome = air2::compile_air_cached(
        Some(&disk_cache),
        &data,
        None,
        input_format,
        target_id,
        &kname,
        &caps,
        workgroup,
        &function_constants,
        &[],
    )
    .map_err(|e| e.to_string())?;

    let hit_tag = if outcome.cache_hit { " [cache-hit]" } else { "" };
    let gi = &outcome.meta.info;
    let stage_name = fn_type_name(gi.fn_type);

    if let Some(out_p) = output_path {
        fs::write(&out_p, &outcome.output.bytes)
            .map_err(|e| format!("failed to write '{}': {e}", out_p.display()))?;
        println!(
            "compiled '{}' [{stage_name}]{hit_tag} -> {} ({} bytes, group={}, bindings=0x{:x}, readonly=0x{:x}, textures=0x{:x}, samplers=0x{:x}, colors=0x{:x}, tg_slots={}, imm=slot{}:{}B)",
            kname,
            out_p.display(),
            outcome.output.bytes.len(),
            gi.bind_group,
            outcome.output.binding_mask,
            outcome.output.readonly_mask,
            gi.texture_mask,
            gi.sampler_mask,
            gi.color_output_mask,
            gi.num_tg_slots,
            gi.immediate_slot,
            gi.immediate_size
        );
    } else {
        let text = String::from_utf8(outcome.output.bytes)
            .map_err(|_| "compiled WGSL output is not valid UTF-8".to_string())?;
        print!("{text}");
    }
    Ok(())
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
    let mut cache_mode: Option<CacheMode> = None;
    let mut cache_dir: Option<String> = None;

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
            "--air-cache" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| "missing value for --air-cache".to_string())?;
                cache_mode = Some(
                    CacheMode::parse_str(s)
                        .ok_or_else(|| format!("invalid --air-cache '{s}' (expected off|ro|rw)"))?,
                );
            }
            flag if flag.starts_with("--air-cache=") => {
                let s = &flag["--air-cache=".len()..];
                cache_mode = Some(
                    CacheMode::parse_str(s)
                        .ok_or_else(|| format!("invalid --air-cache '{s}' (expected off|ro|rw)"))?,
                );
            }
            "--air-cache-dir" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| "missing value for --air-cache-dir".to_string())?;
                cache_dir = Some(parse_cache_dir_arg(s)?);
            }
            flag if flag.starts_with("--air-cache-dir=") => {
                let s = &flag["--air-cache-dir=".len()..];
                cache_dir = Some(parse_cache_dir_arg(s)?);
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
    if archive.functions.is_empty() {
        return Err("metallib contains no shader functions".to_string());
    }

    println!(
        "air2 bench: {} ({} shaders, {} compute, {} iterations)",
        in_path.display(),
        archive.functions.len(),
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

    let explicit_dir = cache_dir.is_some()
        || env::var("KIDO_AIR_CACHE_DIR")
            .ok()
            .is_some_and(|s| !s.is_empty());
    let mut cache_cfg = resolve_cache_config_from_env(cache_mode, cache_dir.as_deref())
        .map_err(|e| e.to_string())?;
    if cache_cfg.mode != CacheMode::Off {
        struct BenchTempDir(Option<PathBuf>);
        impl Drop for BenchTempDir {
            fn drop(&mut self) {
                if let Some(p) = &self.0 {
                    let _ = fs::remove_dir_all(p);
                }
            }
        }
        let mut _temp_guard = BenchTempDir(None);
        if !explicit_dir && cache_cfg.mode == CacheMode::ReadWrite {
            let isolated = env::temp_dir().join(format!(
                "air2-bench-cache-{}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&isolated);
            cache_cfg = CacheConfig::read_write(&isolated);
            _temp_guard.0 = Some(isolated);
        }
        let disk_cache = DiskCache::open(cache_cfg).map_err(|e| e.to_string())?;
        let caps = TargetCaps::from_profile(profile);
        let wg_caps = TargetCaps::from_profile(TargetProfile::WebGpu);
        let input_digest = hash_input_bytes(&data);
        let empty_fc = BTreeMap::new();

        let percentile_ms = |samples: &mut Vec<f64>, p: f64| -> f64 {
            if samples.is_empty() {
                return 0.0;
            }
            samples.sort_by(|a, b| a.total_cmp(b));
            let idx = ((samples.len() - 1) as f64 * p).round() as usize;
            samples[idx.min(samples.len() - 1)]
        };

        let run_cached_bench =
            |label: &str, target_fmt: u32, target_caps: &TargetCaps| -> Result<(), String> {
                let bytes_before = disk_cache.stats().bytes_written;
                let mut cold_ms = Vec::new();
                let mut warm_ms = Vec::new();
                let mut ok_names: Vec<&str> = Vec::new();
                for f in &archive.functions {
                    let t0 = Instant::now();
                    if let Ok(outcome) = air2::compile_air_cached(
                        Some(&disk_cache),
                        &data,
                        Some(input_digest),
                        INPUT_METALLIB,
                        target_fmt,
                        f.name,
                        target_caps,
                        DEF_WG_SIZE,
                        &empty_fc,
                        &[],
                    ) {
                        let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
                        if !outcome.cache_hit {
                            cold_ms.push(elapsed);
                        }
                        ok_names.push(f.name);
                    }
                }
                for _ in 0..iterations {
                    for &name in &ok_names {
                        let t0 = Instant::now();
                        let outcome = air2::compile_air_cached(
                            Some(&disk_cache),
                            &data,
                            Some(input_digest),
                            INPUT_METALLIB,
                            target_fmt,
                            name,
                            target_caps,
                            DEF_WG_SIZE,
                            &empty_fc,
                            &[],
                        )
                        .map_err(|e| e.to_string())?;
                        if outcome.cache_hit {
                            warm_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                        }
                    }
                }
                let cold_p50 = percentile_ms(&mut cold_ms, 0.50);
                let cold_p99 = percentile_ms(&mut cold_ms, 0.99);
                let warm_p50 = percentile_ms(&mut warm_ms, 0.50);
                let warm_p99 = percentile_ms(&mut warm_ms, 0.99);
                let speedup = if warm_p50 > 0.0 && cold_p50 > 0.0 {
                    cold_p50 / warm_p50
                } else {
                    0.0
                };
                let delta_bytes = disk_cache.stats().bytes_written.saturating_sub(bytes_before);
                println!(
                    "  [cache:{label:<9}] {} shaders cold p50={:.3}ms p99={:.3}ms | warm p50={:.3}ms p99={:.3}ms | speedup={:.1}x | disk={} B",
                    ok_names.len(),
                    cold_p50,
                    cold_p99,
                    warm_p50,
                    warm_p99,
                    speedup,
                    delta_bytes
                );
                Ok(())
            };

        if mode == "spirv" || mode == "all" {
            run_cached_bench("spirv", TARGET_SPIRV, &caps)?;
        }
        if mode == "wgsl" || mode == "all" {
            run_cached_bench("wgsl", TARGET_WGSL, &wg_caps)?;
        }
        if mode == "spirv-bda" || mode == "spv-bda" {
            run_cached_bench("spirv-bda", TARGET_SPIRV_BDA, &caps)?;
        }
        if mode == "airn" {
            run_cached_bench("airn", TARGET_AIRN, &caps)?;
        }
    }

    Ok(())
}

fn cmd_subset(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: air2 subset <in.metallib> [--kernels-file <list.txt>] [--kernel <name>...] [--match <pat>...] -o <out.metallib>"
                .to_string(),
        );
    }

    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut spec = SubsetSpec::default();
    let mut allow_missing = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--kernels-file" | "-f" => {
                i += 1;
                let p = args
                    .get(i)
                    .ok_or_else(|| "missing value for --kernels-file".to_string())?;
                let text = fs::read_to_string(p)
                    .map_err(|e| format!("failed to read kernels file '{p}': {e}"))?;
                for line in text.lines() {
                    let trimmed = line.trim();
                    if trimmed.is_empty() || trimmed.starts_with('#') {
                        continue;
                    }
                    if trimmed.contains('*') || trimmed.contains('?') {
                        spec.patterns.push(trimmed.to_string());
                    } else {
                        spec.exact_names.push(trimmed.to_string());
                    }
                }
            }
            "--kernel" | "--function" | "-k" => {
                i += 1;
                spec.exact_names.push(
                    args.get(i)
                        .ok_or_else(|| "missing value for --kernel".to_string())?
                        .clone(),
                );
            }
            "--match" | "-m" => {
                i += 1;
                spec.patterns.push(
                    args.get(i)
                        .ok_or_else(|| "missing value for --match".to_string())?
                        .clone(),
                );
            }
            "--compute-only" => {
                spec.compute_only = true;
            }
            "--strip-reflection" => {
                spec.strip_reflection = true;
            }
            "--allow-missing" => {
                allow_missing = true;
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

    let in_path = input_path.ok_or_else(|| "missing input .metallib path".to_string())?;
    let out_path = output_path.ok_or_else(|| "missing required -o <out.metallib>".to_string())?;
    if spec.exact_names.is_empty() && spec.patterns.is_empty() {
        return Err(
            "subset requires at least one --kernels-file, --kernel, or --match selector"
                .to_string(),
        );
    }

    let data = fs::read(&in_path)
        .map_err(|e| format!("failed to read '{}': {e}", in_path.display()))?;
    let (subset_bytes, report) =
        extract_metallib_subset_with_spec(&data, &spec).map_err(|e| e.to_string())?;

    if !report.missing_exact.is_empty() {
        if allow_missing {
            eprintln!(
                "warning: {} requested kernel(s) not found: {}",
                report.missing_exact.len(),
                report.missing_exact.join(", ")
            );
        } else {
            return Err(format!(
                "requested kernel(s) not found in '{}': {}",
                in_path.display(),
                report.missing_exact.join(", ")
            ));
        }
    }

    fs::write(&out_path, &subset_bytes)
        .map_err(|e| format!("failed to write '{}': {e}", out_path.display()))?;

    let ratio = if report.input_bytes > 0 {
        100.0 * (report.output_bytes as f64) / (report.input_bytes as f64)
    } else {
        0.0
    };
    println!(
        "extracted {}/{} functions -> {} ({} bytes from {} bytes, {:.2}%)",
        report.matched_functions.len(),
        report.total_input_functions,
        out_path.display(),
        report.output_bytes,
        report.input_bytes,
        ratio
    );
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
        "subset" => cmd_subset(&args[1..]),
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
