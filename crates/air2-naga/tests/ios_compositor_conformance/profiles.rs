// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Multi-family GPU driver quirk test profiles spanning all eight GPU families.

use air2_core::quirks::{
    resolve_gpu_quirks, DriverVersion, GpuDeviceDescriptor, GpuDriverId, ResolvedGpuQuirks,
    PCI_VID_AMD, PCI_VID_APPLE, PCI_VID_ARM, PCI_VID_BROADCOM, PCI_VID_INTEL, PCI_VID_NVIDIA,
    PCI_VID_QUALCOMM,
};
use air2_core::{SubgroupMatrixTier, TargetCaps, TargetProfile};
use air2_naga::CompileOptions;

#[derive(Debug, Clone)]
pub struct GpuTestProfile {
    pub name: &'static str,
    pub is_webgpu: bool,
    pub quirks: ResolvedGpuQuirks,
    pub caps: TargetCaps,
}

impl GpuTestProfile {
    pub fn spirv_options(&self, wg: [u32; 3]) -> CompileOptions {
        let mut opts = CompileOptions {
            workgroup_size: wg,
            allow_non_wgsl_builtins: true,
            matrix_tier: if self.caps.subgroup_size == 32 && self.caps.subgroup_ops != 0 {
                SubgroupMatrixTier::Subgroups
            } else {
                SubgroupMatrixTier::Baseline
            },
            ..Default::default()
        };
        opts.apply_spirv_target_caps(&self.caps);
        opts
    }

    pub fn wgsl_options(&self, wg: [u32; 3]) -> CompileOptions {
        let mut opts = CompileOptions {
            workgroup_size: wg,
            allow_non_wgsl_builtins: false,
            allow_vertex_stores: false,
            matrix_tier: self.caps.wgsl_matrix_tier.resolve(&self.caps),
            ..Default::default()
        };
        opts.apply_quirks(self.quirks.flags);
        opts.has_int64 = false;
        opts.has_float16 = false;
        opts.has_storage_16bit = false;
        opts.has_subgroup_extended_types = false;
        opts
    }
}

fn build_profile(
    name: &'static str,
    base: TargetProfile,
    desc: GpuDeviceDescriptor<'_>,
    subgroup_override: Option<u32>,
) -> GpuTestProfile {
    let quirks = resolve_gpu_quirks(&desc);
    let mut caps = TargetCaps::from_profile(base);
    quirks.apply_to_caps(&mut caps);
    assert_eq!(
        caps.quirk_flags, quirks.flags,
        "[{name}] TargetCaps::quirk_flags must retain resolved quirk bitmask"
    );
    if let Some(sg) = subgroup_override {
        caps.subgroup_size = sg;
    }
    GpuTestProfile {
        name,
        is_webgpu: desc.driver_id.is_webgpu(),
        quirks,
        caps,
    }
}

pub fn all_gpu_profiles() -> Vec<GpuTestProfile> {
    vec![
        build_profile(
            "v3d_rpi5",
            TargetProfile::BroadcomV3d,
            GpuDeviceDescriptor::new(
                PCI_VID_BROADCOM,
                GpuDriverId::MesaV3dv,
                Some(DriverVersion::new(26, 2, 8)),
                "V3D 7.1.10.2",
            ),
            None,
        ),
        build_profile(
            "safari_webkit",
            TargetProfile::WebGpu,
            GpuDeviceDescriptor::new(
                0,
                GpuDriverId::WebGpuWebKit,
                Some(DriverVersion::new(27, 2, 0)),
                "Apple WebKit WebGPU",
            ),
            None,
        ),
        build_profile(
            "webgpu_dawn",
            TargetProfile::WebGpu,
            GpuDeviceDescriptor::new(
                0,
                GpuDriverId::WebGpuDawn,
                Some(DriverVersion::new(135, 0, 0)),
                "WebGPU Dawn",
            ),
            None,
        ),
        build_profile(
            "mali_g720_r53p0",
            TargetProfile::MaliPanvk,
            GpuDeviceDescriptor::new(
                PCI_VID_ARM,
                GpuDriverId::ArmProprietary,
                Some(DriverVersion::from_arm_mali_release(53, 0)),
                "Mali-G720-Immortalis MC10",
            ),
            None,
        ),
        build_profile(
            "mali_panvk",
            TargetProfile::MaliPanvk,
            GpuDeviceDescriptor::new(
                PCI_VID_ARM,
                GpuDriverId::MesaPanvk,
                Some(DriverVersion::new(27, 0, 0)),
                "Mali-G610 (Panfrost)",
            ),
            None,
        ),
        build_profile(
            "radv_sg32",
            TargetProfile::VulkanGeneric,
            GpuDeviceDescriptor::new(
                PCI_VID_AMD,
                GpuDriverId::MesaRadv,
                Some(DriverVersion::new(26, 2, 4)),
                "AMD Radeon 610M (RADV RAPHAEL_MENDOCINO)",
            ),
            Some(32),
        ),
        build_profile(
            "radv_gcn_polaris",
            TargetProfile::VulkanGeneric,
            GpuDeviceDescriptor::new(
                PCI_VID_AMD,
                GpuDriverId::MesaRadv,
                Some(DriverVersion::new(26, 2, 4)),
                "AMD Radeon RX 580 (RADV POLARIS10)",
            ),
            None,
        ),
        build_profile(
            "anv_iris",
            TargetProfile::VulkanGeneric,
            GpuDeviceDescriptor::new(
                PCI_VID_INTEL,
                GpuDriverId::IntelOpenSourceMesa,
                Some(DriverVersion::new(26, 2, 4)),
                "Intel(R) Iris(R) Xe Graphics (RPL-P)",
            ),
            Some(32),
        ),
        build_profile(
            "nvidia_desktop",
            TargetProfile::VulkanGeneric,
            GpuDeviceDescriptor::new(
                PCI_VID_NVIDIA,
                GpuDriverId::NvidiaProprietary,
                Some(DriverVersion::new(560, 35, 3)),
                "NVIDIA GeForce RTX Desktop",
            ),
            Some(32),
        ),
        build_profile(
            "adreno_turnip",
            TargetProfile::VulkanGeneric,
            GpuDeviceDescriptor::new(
                PCI_VID_QUALCOMM,
                GpuDriverId::MesaTurnip,
                Some(DriverVersion::new(26, 2, 7)),
                "Turnip Adreno (TM) 643",
            ),
            Some(64),
        ),
        build_profile(
            "apple_honeykrisp",
            TargetProfile::VulkanGeneric,
            GpuDeviceDescriptor::new(
                PCI_VID_APPLE,
                GpuDriverId::MesaHoneykrisp,
                Some(DriverVersion::new(26, 1, 0)),
                "Apple AGX (Honeykrisp)",
            ),
            Some(32),
        ),
    ]
}

pub fn find_profile<'a>(profiles: &'a [GpuTestProfile], name: &str) -> &'a GpuTestProfile {
    profiles
        .iter()
        .find(|p| p.name == name)
        .unwrap_or_else(|| panic!("missing profile '{name}'"))
}
