// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Graphics resource and builtin argument prescan for vertex/fragment/compute shaders.

use std::collections::{BTreeSet, HashMap};

use air2_core::air_ir::{AirConst, AirInst, AirValue, AirValueKind, CastOp, ValueId};
use air2_core::graphics_ir::ShaderStageKind;

use crate::air2naga::LowerCtx;

use super::GraphicsPrescan;

impl<'a> LowerCtx<'a> {
    pub(crate) fn effective_bind_group(&self) -> u32 {
        match self.entry_meta.stage {
            ShaderStageKind::Compute | ShaderStageKind::Vertex => self.options.bind_group,
            ShaderStageKind::Fragment => self.options.fragment_bind_group,
        }
    }

    pub(crate) fn prescan_graphics_resources(&self) -> GraphicsPrescan {
        let mut parent: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
        let mut referenced_args = BTreeSet::new();
        let arg_base = self.func.arg_value_base;
        let arg_end = arg_base + self.func.param_tys.len();

        for bb in &self.func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::Gep { result, base, .. } => {
                        parent.entry(*result).or_default().push(*base);
                    }
                    AirInst::Cast {
                        result,
                        op: CastOp::BitCast | CastOp::AddrSpaceCast,
                        operand,
                        ..
                    } => {
                        parent.entry(*result).or_default().push(*operand);
                    }
                    AirInst::Phi {
                        result, incoming, ..
                    } => {
                        let e = parent.entry(*result).or_default();
                        for &(v, _) in incoming {
                            e.push(v);
                        }
                    }
                    AirInst::Select {
                        result,
                        true_val,
                        false_val,
                        ..
                    } => {
                        let e = parent.entry(*result).or_default();
                        e.push(*true_val);
                        e.push(*false_val);
                    }
                    _ => {}
                }
                crate::air2naga::for_each_inst_operand(inst, &mut |v| {
                    if v >= arg_base && v < arg_end {
                        referenced_args.insert(v);
                    }
                });
            }
        }

        // Also walk module-level and function-local constant GEPs/casts (e.g., constexpr sampler casts).
        for (vid, v) in self.air.module_values.iter().enumerate() {
            match &v.kind {
                AirValueKind::Const(AirConst::ConstGep { base, .. }) => {
                    parent.entry(vid).or_default().push(*base);
                }
                AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                    parent.entry(vid).or_default().push(*val);
                }
                _ => {}
            }
        }
        let mod_len = self.air.module_values.len();
        for (li, v) in self.func.local_values.iter().enumerate() {
            let vid = mod_len + li;
            match &v.kind {
                AirValueKind::Const(AirConst::ConstGep { base, .. }) => {
                    parent.entry(vid).or_default().push(*base);
                }
                AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                    parent.entry(vid).or_default().push(*val);
                }
                _ => {}
            }
        }

        Self::propagate_agg_and_alloca_ptr_parents(self.air, self.func, &mut parent);

        let find_roots = |start: ValueId| -> Vec<ValueId> {
            let mut roots = Vec::new();
            let mut seen = BTreeSet::new();
            let mut stack = vec![start];
            while let Some(v) = stack.pop() {
                if !seen.insert(v) {
                    continue;
                }
                if let Some(ps) = parent.get(&v) {
                    for &p in ps {
                        stack.push(p);
                    }
                } else {
                    roots.push(v);
                }
            }
            roots
        };

        let mut scan = GraphicsPrescan {
            referenced_args,
            ..Default::default()
        };

        // Compute per-helper texture/sampler parameter usage (and collect module-level
        // constexpr samplers used directly inside outlined helpers) via fixed-point iteration.
        let mut h_used_tex: HashMap<usize, BTreeSet<usize>> = HashMap::new();
        let mut h_depth_tex: HashMap<usize, BTreeSet<usize>> = HashMap::new();
        let mut h_written_tex: HashMap<usize, BTreeSet<usize>> = HashMap::new();
        let mut h_used_samp: HashMap<usize, BTreeSet<usize>> = HashMap::new();
        let mut h_cmp_samp: HashMap<usize, BTreeSet<usize>> = HashMap::new();

        if !self.helpers.is_empty() {
            // Build per-helper provenance parent maps once.
            let mut h_parents: HashMap<usize, HashMap<ValueId, Vec<ValueId>>> = HashMap::new();
            for (&hidx, hf) in self.helpers {
                let mut hp: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
                for bb in &hf.blocks {
                    for inst in &bb.insts {
                        match inst {
                            AirInst::Gep { result, base, .. } => {
                                hp.entry(*result).or_default().push(*base);
                            }
                            AirInst::Cast {
                                result,
                                op: CastOp::BitCast | CastOp::AddrSpaceCast,
                                operand,
                                ..
                            } => {
                                hp.entry(*result).or_default().push(*operand);
                            }
                            AirInst::Phi {
                                result, incoming, ..
                            } => {
                                let e = hp.entry(*result).or_default();
                                for &(v, _) in incoming {
                                    e.push(v);
                                }
                            }
                            AirInst::Select {
                                result,
                                true_val,
                                false_val,
                                ..
                            } => {
                                let e = hp.entry(*result).or_default();
                                e.push(*true_val);
                                e.push(*false_val);
                            }
                            _ => {}
                        }
                    }
                }
                for (vid, v) in self.air.module_values.iter().enumerate() {
                    match &v.kind {
                        AirValueKind::Const(AirConst::ConstGep { base, .. }) => {
                            hp.entry(vid).or_default().push(*base);
                        }
                        AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                            hp.entry(vid).or_default().push(*val);
                        }
                        _ => {}
                    }
                }
                for (li, v) in hf.local_values.iter().enumerate() {
                    let vid = mod_len + li;
                    match &v.kind {
                        AirValueKind::Const(AirConst::ConstGep { base, .. }) => {
                            hp.entry(vid).or_default().push(*base);
                        }
                        AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                            hp.entry(vid).or_default().push(*val);
                        }
                        _ => {}
                    }
                }
                h_parents.insert(hidx, hp);
            }

            let find_helper_roots =
                |hp: &HashMap<ValueId, Vec<ValueId>>, start: ValueId| -> Vec<ValueId> {
                    let mut roots = Vec::new();
                    let mut seen = BTreeSet::new();
                    let mut stack = vec![start];
                    while let Some(v) = stack.pop() {
                        if !seen.insert(v) {
                            continue;
                        }
                        if let Some(ps) = hp.get(&v) {
                            for &p in ps {
                                stack.push(p);
                            }
                        } else {
                            roots.push(v);
                        }
                    }
                    roots
                };

            loop {
                let mut changed = false;
                for (&hidx, hf) in self.helpers {
                    let hp = &h_parents[&hidx];
                    let h_arg_base = hf.arg_value_base;
                    let h_arg_end = h_arg_base + hf.param_tys.len();
                    for bb in &hf.blocks {
                        for inst in &bb.insts {
                            let AirInst::Call { callee, args, .. } = inst else {
                                continue;
                            };
                            let Ok(AirValue {
                                kind: AirValueKind::Function(ci),
                                ..
                            }) = self.air.resolve_value(hf, *callee)
                            else {
                                continue;
                            };
                            if self.helpers.contains_key(ci) {
                                let mut prop = |src_map: &mut HashMap<usize, BTreeSet<usize>>,
                                                dst_global: &mut BTreeSet<ValueId>| {
                                    let params: Vec<usize> = src_map
                                        .get(ci)
                                        .map(|s| s.iter().copied().collect())
                                        .unwrap_or_default();
                                    for p in params {
                                        if let Some(&arg_v) = args.get(p) {
                                            for r in find_helper_roots(hp, arg_v) {
                                                if r >= h_arg_base && r < h_arg_end {
                                                    if src_map
                                                        .entry(hidx)
                                                        .or_default()
                                                        .insert(r - h_arg_base)
                                                    {
                                                        changed = true;
                                                    }
                                                } else if r < mod_len {
                                                    dst_global.insert(r);
                                                }
                                            }
                                        }
                                    }
                                };
                                prop(&mut h_used_tex, &mut scan.used_textures);
                                prop(&mut h_depth_tex, &mut scan.depth_textures);
                                prop(&mut h_written_tex, &mut scan.written_textures);
                                prop(&mut h_used_samp, &mut scan.used_samplers);
                                prop(&mut h_cmp_samp, &mut scan.comparison_samplers);
                                continue;
                            }
                            let cname = self.air.functions[*ci].name.as_str();
                            let mut mark = |val: ValueId,
                                            param_map: &mut HashMap<usize, BTreeSet<usize>>,
                                            global_set: &mut BTreeSet<ValueId>| {
                                for r in find_helper_roots(hp, val) {
                                    if r >= h_arg_base && r < h_arg_end {
                                        if param_map
                                            .entry(hidx)
                                            .or_default()
                                            .insert(r - h_arg_base)
                                        {
                                            changed = true;
                                        }
                                    } else if r < mod_len {
                                        global_set.insert(r);
                                    }
                                }
                            };
                            if cname.starts_with("air.sample_") || cname.starts_with("air.gather_")
                            {
                                if let Some(&tex) = args.first() {
                                    mark(tex, &mut h_used_tex, &mut scan.used_textures);
                                    if cname.contains("_depth_") {
                                        mark(tex, &mut h_depth_tex, &mut scan.depth_textures);
                                    }
                                }
                                if let Some(&samp) = args.get(1) {
                                    mark(samp, &mut h_used_samp, &mut scan.used_samplers);
                                    if cname.starts_with("air.sample_compare_") {
                                        mark(samp, &mut h_cmp_samp, &mut scan.comparison_samplers);
                                    }
                                }
                            } else if cname.starts_with("air.read_texture_")
                                || cname.starts_with("air.read_depth_")
                            {
                                if let Some(&tex) = args.first() {
                                    mark(tex, &mut h_used_tex, &mut scan.used_textures);
                                    if cname.starts_with("air.read_depth_") {
                                        mark(tex, &mut h_depth_tex, &mut scan.depth_textures);
                                    }
                                }
                            } else if cname.starts_with("air.write_texture_") {
                                if let Some(&tex) = args.first() {
                                    mark(tex, &mut h_used_tex, &mut scan.used_textures);
                                    mark(tex, &mut h_written_tex, &mut scan.written_textures);
                                }
                            } else if cname.starts_with("air.get_width_texture_")
                                || cname.starts_with("air.get_height_texture_")
                                || cname.starts_with("air.get_depth_texture_")
                                || cname.starts_with("air.get_num_mip")
                                || cname.starts_with("air.get_array_size_")
                                || cname.starts_with("air.get_num_samples_")
                                || cname.starts_with("air.calculate_")
                            {
                                if let Some(&tex) = args.first() {
                                    mark(tex, &mut h_used_tex, &mut scan.used_textures);
                                }
                            }
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }

        for bb in &self.func.blocks {
            for inst in &bb.insts {
                let AirInst::Call { callee, args, .. } = inst else {
                    continue;
                };
                if let Ok(AirValue {
                    kind: AirValueKind::Function(ci),
                    ..
                }) = self.air.resolve_value(self.func, *callee)
                {
                    if self.helpers.contains_key(ci) {
                        if let Some(ps) = h_used_tex.get(ci) {
                            for &p in ps {
                                if let Some(&v) = args.get(p) {
                                    for r in find_roots(v) {
                                        scan.used_textures.insert(r);
                                    }
                                }
                            }
                        }
                        if let Some(ps) = h_depth_tex.get(ci) {
                            for &p in ps {
                                if let Some(&v) = args.get(p) {
                                    for r in find_roots(v) {
                                        scan.depth_textures.insert(r);
                                    }
                                }
                            }
                        }
                        if let Some(ps) = h_written_tex.get(ci) {
                            for &p in ps {
                                if let Some(&v) = args.get(p) {
                                    for r in find_roots(v) {
                                        scan.written_textures.insert(r);
                                    }
                                }
                            }
                        }
                        if let Some(ps) = h_used_samp.get(ci) {
                            for &p in ps {
                                if let Some(&v) = args.get(p) {
                                    for r in find_roots(v) {
                                        scan.used_samplers.insert(r);
                                    }
                                }
                            }
                        }
                        if let Some(ps) = h_cmp_samp.get(ci) {
                            for &p in ps {
                                if let Some(&v) = args.get(p) {
                                    for r in find_roots(v) {
                                        scan.comparison_samplers.insert(r);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                }
                let Some(cname) = self.callee_name(*callee) else {
                    continue;
                };
                if cname.starts_with("air.sample_") || cname.starts_with("air.gather_") {
                    if let Some(&tex) = args.first() {
                        for r in find_roots(tex) {
                            scan.used_textures.insert(r);
                            if cname.contains("_depth_") {
                                scan.depth_textures.insert(r);
                            }
                        }
                    }
                    if let Some(&samp) = args.get(1) {
                        for r in find_roots(samp) {
                            scan.used_samplers.insert(r);
                            if cname.starts_with("air.sample_compare_") {
                                scan.comparison_samplers.insert(r);
                            }
                        }
                    }
                } else if cname.starts_with("air.read_texture_") || cname.starts_with("air.read_depth_") {
                    if let Some(&tex) = args.first() {
                        for r in find_roots(tex) {
                            scan.used_textures.insert(r);
                            if cname.starts_with("air.read_depth_") {
                                scan.depth_textures.insert(r);
                            }
                        }
                    }
                } else if cname.starts_with("air.write_texture_") {
                    if let Some(&tex) = args.first() {
                        for r in find_roots(tex) {
                            scan.used_textures.insert(r);
                            scan.written_textures.insert(r);
                        }
                    }
                } else if cname.starts_with("air.get_width_texture_")
                    || cname.starts_with("air.get_height_texture_")
                    || cname.starts_with("air.get_depth_texture_")
                    || cname.starts_with("air.get_num_mip")
                    || cname.starts_with("air.get_array_size_")
                    || cname.starts_with("air.get_num_samples_")
                {
                    if let Some(&tex) = args.first() {
                        for r in find_roots(tex) {
                            scan.used_textures.insert(r);
                        }
                    }
                }
            }
        }

        scan
    }

}
