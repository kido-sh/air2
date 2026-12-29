// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! SPIR-V (`spirv-val` + `naga::front::spv`) and WGSL (`naga::front::wgsl`)
//! validation and structural instruction inspection helpers.

use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SPV_COUNTER: AtomicU64 = AtomicU64::new(0);

pub fn run_spirv_val_if_installed(words: &[u32], label: &str) {
    assert!(words.len() >= 16, "{label}: SPIR-V binary too small");
    assert_eq!(words[0], 0x0723_0203, "{label}: invalid SPIR-V magic");

    let Ok(st) = std::process::Command::new("spirv-val")
        .arg("--version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
    else {
        return;
    };
    if !st.success() {
        return;
    }

    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let seq = TEMP_SPV_COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "air2_ios_conf_{}_{}_{}.spv",
        std::process::id(),
        seq,
        label
    ));
    std::fs::write(&path, &bytes).expect("write temp spirv");
    let out = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .arg(&path)
        .output()
        .expect("invoke spirv-val");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "spirv-val failed for {label}:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

pub fn validate_spirv_roundtrip(words: &[u32], expected_stage: naga::ShaderStage, label: &str) {
    assert!(words.len() > 16, "{label}: SPIR-V binary too small");
    assert_eq!(words[0], 0x0723_0203, "{label}: invalid SPIR-V magic word");
    assert!(
        words[1] >= 0x0001_0500,
        "{label}: expected SPIR-V >= 1.5 for Vulkan 1.3, got 0x{:08x}",
        words[1]
    );
    let expected_exec_model = match expected_stage {
        naga::ShaderStage::Vertex => 0u32,
        naga::ShaderStage::Fragment => 4u32,
        naga::ShaderStage::Compute => 5u32,
        _ => u32::MAX,
    };
    let mut found_entry = false;
    let mut pos = 5usize;
    while pos < words.len() {
        let wc = (words[pos] >> 16) as usize;
        let op = (words[pos] & 0xFFFF) as u16;
        assert!(
            wc > 0 && pos + wc <= words.len(),
            "{label}: corrupt SPIR-V instruction"
        );
        // OpEntryPoint = 15, operand[0] = Execution Model
        if op == 15 && wc >= 4 && words[pos + 1] == expected_exec_model {
            found_entry = true;
        }
        pos += wc;
    }
    assert!(
        found_entry,
        "{label}: SPIR-V missing OpEntryPoint for {expected_stage:?}"
    );

    run_spirv_val_if_installed(words, label);

    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let spv_opts = naga::front::spv::Options {
        adjust_coordinate_space: false,
        strict_capabilities: false,
        block_ctx_dump_prefix: None,
    };
    // Naga's spv-in does not parse Vulkan SubpassData (Dim=6),
    // SPV_EXT_shader_stencil_export, or StorageImageRead/WriteWithoutFormat (55/56),
    // so skip spv-in when any of those are present and rely on
    // spirv-val (--target-env vulkan1.3) + structural SPIR-V checks above.
    if spv_has_subpass_data(words)
        || spv_has_extension(words, "SPV_EXT_shader_stencil_export")
        || spv_has_capability(words, 55)
        || spv_has_capability(words, 56)
    {
        return;
    }
    let parsed = naga::front::spv::parse_u8_slice(&bytes, &spv_opts)
        .unwrap_or_else(|e| panic!("naga spv-in failed for {label}: {e}"));
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator.validate(&parsed).unwrap_or_else(|e| {
        panic!(
            "naga SPIR-V validate failed for {label}: {}",
            e.emit_to_string("")
        )
    });
    assert!(
        parsed
            .entry_points
            .iter()
            .any(|ep| ep.stage == expected_stage),
        "{label}: round-tripped SPIR-V missing expected stage {expected_stage:?}"
    );
}

pub fn validate_wgsl_source(wgsl: &str, caps: naga::valid::Capabilities, label: &str) {
    // Naga's wgsl-out emits standard WebGPU `enable subgroups;` +
    // `diagnostic(off, subgroup_uniformity);` while Naga's wgsl-in currently treats
    // `enable subgroups;` as an unimplemented enable-extension even though it parses
    // and validates `subgroupAdd`/`subgroupShuffleXor` when `Capabilities::SUBGROUP`
    // is granted. Strip only that enable line when round-tripping through wgsl-in.
    let parse_src = if caps.contains(naga::valid::Capabilities::SUBGROUP) {
        wgsl.replace("enable subgroups;\n", "")
    } else {
        wgsl.to_string()
    };
    let parsed = naga::front::wgsl::parse_str(&parse_src)
        .unwrap_or_else(|e| panic!("WGSL parse failed for {label}: {e}\n{wgsl}"));
    let mut validator = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps);
    if caps.contains(naga::valid::Capabilities::SUBGROUP) {
        validator
            .subgroup_stages(
                naga::valid::ShaderStages::COMPUTE | naga::valid::ShaderStages::FRAGMENT,
            )
            .subgroup_operations(naga::valid::SubgroupOperationSet::all());
    }
    validator.validate(&parsed).unwrap_or_else(|e| {
        panic!(
            "WGSL validate failed for {label}: {}\n{wgsl}",
            e.emit_to_string("")
        )
    });
}

pub fn spv_has_opcode(words: &[u32], opcode: u16) -> bool {
    let mut pos = 5usize;
    while pos < words.len() {
        let wc = (words[pos] >> 16) as usize;
        if wc == 0 || pos + wc > words.len() {
            return false;
        }
        let op = (words[pos] & 0xFFFF) as u16;
        if op == opcode {
            return true;
        }
        pos += wc;
    }
    false
}

pub fn spv_has_group_non_uniform_opcode(words: &[u32]) -> bool {
    // SPIR-V 1.3+ OpGroupNonUniform* opcodes span 333..=363.
    let mut pos = 5usize;
    while pos < words.len() {
        let wc = (words[pos] >> 16) as usize;
        if wc == 0 || pos + wc > words.len() {
            return false;
        }
        let op = (words[pos] & 0xFFFF) as u16;
        if (333..=363).contains(&op) {
            return true;
        }
        pos += wc;
    }
    false
}

pub fn spv_has_capability(words: &[u32], cap: u32) -> bool {
    let mut pos = 5usize;
    while pos < words.len() {
        let wc = (words[pos] >> 16) as usize;
        if wc == 0 || pos + wc > words.len() {
            return false;
        }
        let op = (words[pos] & 0xFFFF) as u16;
        if op == 17 && wc == 2 && words[pos + 1] == cap {
            return true;
        }
        pos += wc;
    }
    false
}

pub fn spv_has_decoration(words: &[u32], dec: u32, operand: u32) -> bool {
    let mut pos = 5usize;
    while pos < words.len() {
        let wc = (words[pos] >> 16) as usize;
        if wc == 0 || pos + wc > words.len() {
            return false;
        }
        let op = (words[pos] & 0xFFFF) as u16;
        if op == 71 && wc >= 4 && words[pos + 2] == dec && words[pos + 3] == operand {
            return true;
        }
        pos += wc;
    }
    false
}

pub fn spv_has_extension(words: &[u32], ext_name: &str) -> bool {
    let mut pos = 5usize;
    while pos < words.len() {
        let wc = (words[pos] >> 16) as usize;
        if wc == 0 || pos + wc > words.len() {
            return false;
        }
        let op = (words[pos] & 0xFFFF) as u16;
        // OpExtension = 10
        if op == 10 && wc >= 2 {
            let mut bytes = Vec::with_capacity((wc - 1) * 4);
            for &w in &words[pos + 1..pos + wc] {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            if let Some(nul) = bytes.iter().position(|&b| b == 0) {
                bytes.truncate(nul);
            }
            if bytes.as_slice() == ext_name.as_bytes() {
                return true;
            }
        }
        pos += wc;
    }
    false
}

pub fn spv_has_subpass_data(words: &[u32]) -> bool {
    let mut pos = 5usize;
    while pos < words.len() {
        let wc = (words[pos] >> 16) as usize;
        if wc == 0 || pos + wc > words.len() {
            return false;
        }
        let op = (words[pos] & 0xFFFF) as u16;
        if op == 25 && wc >= 9 && words[pos + 3] == 6 && words[pos + 7] == 2 {
            return true;
        }
        pos += wc;
    }
    false
}
