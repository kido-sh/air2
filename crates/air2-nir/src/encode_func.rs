// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Function SSA renumbering and structured instruction stream encoder for `air2-nir`.

use std::collections::HashMap;
use std::sync::Arc;

use air2_core::error::AirError;
use air2_lower::{
    func_const_to_lir_const, lir_type_layout, AirLowerOptions, LirBarrierFlags, LirBarrierScope,
    LirBlock, LirConst, LirFunc, LirInst, LirParamKind, LirPtr, LirSubgroupScope, LirType,
    LirValId, PtrRoot, PtrSpace, RootId,
};

use crate::encode::{ConstEntry, EncFunc, EncInst, TypePool};
use crate::encode_tables::{
    add_const, encode_access, encode_atomic_rmw, encode_binop, encode_builtin, encode_cast,
    encode_cmp, encode_math, encode_root, encode_space, encode_subgroup,
};
use crate::format::{
    AIRN_NO_SSA, AIRN_OP_ALLOCA, AIRN_OP_ATOMIC_CAS, AIRN_OP_ATOMIC_RMW, AIRN_OP_BARRIER,
    AIRN_OP_BINOP, AIRN_OP_BREAK, AIRN_OP_CAST, AIRN_OP_CMP, AIRN_OP_CONST, AIRN_OP_CONTINUE,
    AIRN_OP_ELSE, AIRN_OP_EXTRACT_ELEM, AIRN_OP_EXTRACT_VAL, AIRN_OP_FENCE, AIRN_OP_FREEZE,
    AIRN_OP_GEP, AIRN_OP_GLOBAL_ADDR, AIRN_OP_IF_BEGIN, AIRN_OP_IF_END, AIRN_OP_INSERT_ELEM,
    AIRN_OP_INSERT_VAL, AIRN_OP_LOAD, AIRN_OP_LOOP_BEGIN, AIRN_OP_LOOP_END, AIRN_OP_MATH,
    AIRN_OP_MEMCOPY, AIRN_OP_MEMSET, AIRN_OP_PHI_READ, AIRN_OP_PHI_WRITE, AIRN_OP_READ_BUILTIN,
    AIRN_OP_READ_FUNC_CONST, AIRN_OP_RETURN, AIRN_OP_SELECT, AIRN_OP_SHUFFLE_VEC, AIRN_OP_STORE,
    AIRN_OP_SUBGROUP, AIRN_OP_SWITCH_BEGIN, AIRN_OP_SWITCH_CASE, AIRN_OP_SWITCH_DEFAULT,
    AIRN_OP_SWITCH_END, AIRN_OP_UNOP, AIRN_OP_UNREACHABLE, AIRN_PARAM_BINDING, AIRN_PARAM_BUILTIN,
    AIRN_PARAM_DISABLED_FC, AIRN_PARAM_PLAIN, AIRN_PARAM_TG_SLOT,
};

struct FuncEncCtx<'a> {
    func: &'a LirFunc,
    types: &'a mut TypePool,
    consts: &'a mut Vec<ConstEntry>,
    void_ty: u32,
    options: &'a AirLowerOptions,
    global_root_to_idx: &'a HashMap<RootId, (u32, PtrSpace)>,

    ssa_map: HashMap<LirValId, u32>,
    val_types: HashMap<LirValId, LirType>,
    val_def_scope: HashMap<LirValId, u32>,
    scope_stack: Vec<u32>,
    next_scope_id: u32,
    next_ssa: u32,
    locals: Vec<[u32; 4]>,
    local_id_map: HashMap<u32, u32>,
    phis: Vec<[u32; 2]>,
    phi_val_to_id: HashMap<LirValId, u32>,
    escaped_phi: HashMap<LirValId, (u32, LirType)>,
    insts: Vec<EncInst>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_func(
    func: &LirFunc,
    types: &mut TypePool,
    consts: &mut Vec<ConstEntry>,
    void_ty: u32,
    options: &AirLowerOptions,
    root_to_slot: &HashMap<RootId, u32>,
    global_val_info: &[(LirValId, u32, PtrSpace)],
    global_root_to_idx: &HashMap<RootId, (u32, PtrSpace)>,
) -> Result<EncFunc, AirError> {
    let ret_type = types.intern(&func.ret_ty);
    let mut ctx = FuncEncCtx {
        func,
        types,
        consts,
        void_ty,
        options,
        global_root_to_idx,
        ssa_map: HashMap::new(),
        val_types: HashMap::new(),
        val_def_scope: HashMap::new(),
        scope_stack: vec![0],
        next_scope_id: 1,
        next_ssa: 0,
        locals: Vec::new(),
        local_id_map: HashMap::new(),
        phis: Vec::new(),
        phi_val_to_id: HashMap::new(),
        escaped_phi: HashMap::new(),
        insts: Vec::new(),
    };

    // 1. Register parameters with dense SSA IDs.
    let mut enc_params = Vec::with_capacity(func.params.len());
    for p in &func.params {
        let ssa = ctx.alloc_ssa_for(p.value, &p.ty);
        let ty_id = ctx.types.intern(&p.ty);
        let (kind, arg0, arg1) = match &p.kind {
            LirParamKind::Plain => (AIRN_PARAM_PLAIN, 0, 0),
            LirParamKind::Builtin(bi) => (AIRN_PARAM_BUILTIN, encode_builtin(*bi)?, 0),
            LirParamKind::Binding(r) => {
                let slot = root_to_slot.get(r).copied().unwrap_or(0);
                (AIRN_PARAM_BINDING, r.0, slot)
            }
            LirParamKind::TgSlot { slot, root } => (AIRN_PARAM_TG_SLOT, root.0, *slot),
            LirParamKind::DisabledFc => (AIRN_PARAM_DISABLED_FC, 0, 0),
            other => {
                return Err(AirError::Unsupported(format!(
                    "parameter kind {other:?} is unsupported in AIRN v1 compute"
                )));
            }
        };
        enc_params.push([ssa, ty_id, kind, arg0, arg1]);
    }

    // 2. Materialize all function constants and globals at function entry in deterministic order
    //    so every subsequent use is strictly dominated across all CFG scopes.
    for (&vid, (cty, cval)) in &func.consts {
        if let LirConst::GlobalAddr { root, byte_offset } = cval {
            if let Some(&(gidx, gspace)) = ctx.global_root_to_idx.get(root) {
                let gptr_ty = LirType::Ptr { space: gspace };
                let ptr_ty = ctx.types.intern(&gptr_ty);
                let base_ssa = if *byte_offset == 0 {
                    ctx.alloc_ssa_for(vid, &gptr_ty)
                } else {
                    ctx.alloc_ssa()
                };
                ctx.insts.push(EncInst {
                    opcode: AIRN_OP_GLOBAL_ADDR,
                    subop: 0,
                    result_ssa: base_ssa,
                    type_id: ptr_ty,
                    extra: vec![gidx],
                });
                if *byte_offset != 0 {
                    let i64_ty = LirType::Int {
                        bits: 64,
                        signed: true,
                    };
                    let off_cid = add_const(
                        ctx.types,
                        ctx.consts,
                        &i64_ty,
                        &LirConst::Int {
                            bits: 64,
                            value: *byte_offset as u64,
                        },
                    );
                    let i64_tid = ctx.types.intern(&i64_ty);
                    let off_ssa = ctx.alloc_ssa();
                    ctx.insts.push(EncInst {
                        opcode: AIRN_OP_CONST,
                        subop: 0,
                        result_ssa: off_ssa,
                        type_id: i64_tid,
                        extra: vec![off_cid],
                    });
                    let u8_tid = ctx.types.intern(&LirType::Int {
                        bits: 8,
                        signed: false,
                    });
                    let gep_ssa = ctx.alloc_ssa_for(vid, &gptr_ty);
                    ctx.insts.push(EncInst {
                        opcode: AIRN_OP_GEP,
                        subop: 0,
                        result_ssa: gep_ssa,
                        type_id: ptr_ty,
                        extra: vec![base_ssa, u8_tid, 1, off_ssa],
                    });
                }
                continue;
            }
        }
        let cid = add_const(ctx.types, ctx.consts, cty, cval);
        let ty_id = ctx.types.intern(cty);
        let ssa = ctx.alloc_ssa_for(vid, cty);
        ctx.insts.push(EncInst {
            opcode: AIRN_OP_CONST,
            subop: 0,
            result_ssa: ssa,
            type_id: ty_id,
            extra: vec![cid],
        });
    }
    for &(gvid, gidx, gspace) in global_val_info {
        let pty = LirType::Ptr { space: gspace };
        let ptr_ty = ctx.types.intern(&pty);
        let ssa = ctx.alloc_ssa_for(gvid, &pty);
        ctx.insts.push(EncInst {
            opcode: AIRN_OP_GLOBAL_ADDR,
            subop: 0,
            result_ssa: ssa,
            type_id: ptr_ty,
            extra: vec![gidx],
        });
    }

    // 3. Pre-register all PHIs, allocas, and any SSA defs escaping their lexical CFG scope.
    ctx.prescan_phis_and_allocas(&func.blocks)?;
    ctx.prescan_escaped_vals(&func.blocks);

    // 4. Emit structured instruction stream.
    ctx.emit_blocks(&func.blocks)?;

    Ok(EncFunc {
        name: func.name.clone(),
        is_entry: func.is_entry,
        ret_type,
        params: enc_params,
        num_ssa_defs: ctx.next_ssa,
        locals: ctx.locals,
        phis: ctx.phis,
        insts: ctx.insts,
    })
}

impl<'a> FuncEncCtx<'a> {
    fn alloc_ssa(&mut self) -> u32 {
        let id = self.next_ssa;
        self.next_ssa += 1;
        id
    }

    fn alloc_ssa_for(&mut self, vid: LirValId, ty: &LirType) -> u32 {
        let id = self.alloc_ssa();
        self.ssa_map.insert(vid, id);
        self.val_types.insert(vid, ty.clone());
        let cur_scope = *self.scope_stack.last().unwrap_or(&0);
        self.val_def_scope.insert(vid, cur_scope);
        id
    }

    fn maybe_spill_escaped(&mut self, vid: LirValId, ssa: u32) {
        if let Some(&(pid, _)) = self.escaped_phi.get(&vid) {
            self.insts.push(EncInst {
                opcode: AIRN_OP_PHI_WRITE,
                subop: 0,
                result_ssa: AIRN_NO_SSA,
                type_id: self.void_ty,
                extra: vec![pid, ssa],
            });
        }
    }

    fn lookup_ssa(&mut self, vid: LirValId) -> Result<u32, AirError> {
        if let Some(&id) = self.ssa_map.get(&vid) {
            let dscope = self.val_def_scope.get(&vid).copied().unwrap_or(0);
            if self.scope_stack.contains(&dscope) {
                return Ok(id);
            }
            if let Some(&(pid, ref ty)) = self.escaped_phi.get(&vid) {
                let ty_id = self.types.intern(ty);
                let tmp = self.alloc_ssa();
                self.insts.push(EncInst {
                    opcode: AIRN_OP_PHI_READ,
                    subop: 0,
                    result_ssa: tmp,
                    type_id: ty_id,
                    extra: vec![pid],
                });
                return Ok(tmp);
            }
            if let Some(&pid) = self.phi_val_to_id.get(&vid) {
                let ty = self.val_types.get(&vid).cloned().unwrap_or(LirType::Int {
                    bits: 32,
                    signed: false,
                });
                let ty_id = self.types.intern(&ty);
                let tmp = self.alloc_ssa();
                self.insts.push(EncInst {
                    opcode: AIRN_OP_PHI_READ,
                    subop: 0,
                    result_ssa: tmp,
                    type_id: ty_id,
                    extra: vec![pid],
                });
                return Ok(tmp);
            }
            return Ok(id);
        }
        Err(AirError::Lower(format!(
            "unresolved SSA value %{} during AIRN encoding",
            vid.0
        )))
    }

    fn lookup_ptr_ssa(&mut self, lp: &LirPtr) -> Result<u32, AirError> {
        if lp.root == PtrRoot::Flat {
            return Err(AirError::Unsupported(
                "flat physical pointer without Root Block provenance is unsupported in AIRN v1"
                    .to_string(),
            ));
        }
        if self.ssa_map.contains_key(&lp.val) {
            return self.lookup_ssa(lp.val);
        }
        if let PtrRoot::Global(r) = lp.root {
            if let Some(&(gidx, gspace)) = self.global_root_to_idx.get(&r) {
                let ptr_ty = self.types.intern(&LirType::Ptr { space: gspace });
                let base_ssa = self.alloc_ssa();
                self.insts.push(EncInst {
                    opcode: AIRN_OP_GLOBAL_ADDR,
                    subop: 0,
                    result_ssa: base_ssa,
                    type_id: ptr_ty,
                    extra: vec![gidx],
                });
                if let Some(off) = lp.const_offset {
                    if off != 0 {
                        let i64_ty = LirType::Int {
                            bits: 64,
                            signed: true,
                        };
                        let off_cid = add_const(
                            self.types,
                            self.consts,
                            &i64_ty,
                            &LirConst::Int {
                                bits: 64,
                                value: off as u64,
                            },
                        );
                        let i64_tid = self.types.intern(&i64_ty);
                        let off_ssa = self.alloc_ssa();
                        self.insts.push(EncInst {
                            opcode: AIRN_OP_CONST,
                            subop: 0,
                            result_ssa: off_ssa,
                            type_id: i64_tid,
                            extra: vec![off_cid],
                        });
                        let u8_tid = self.types.intern(&LirType::Int {
                            bits: 8,
                            signed: false,
                        });
                        let gep_ssa = self.alloc_ssa();
                        self.insts.push(EncInst {
                            opcode: AIRN_OP_GEP,
                            subop: 0,
                            result_ssa: gep_ssa,
                            type_id: ptr_ty,
                            extra: vec![base_ssa, u8_tid, 1, off_ssa],
                        });
                        return Ok(gep_ssa);
                    }
                }
                return Ok(base_ssa);
            }
        }
        if matches!(lp.root, PtrRoot::Null | PtrRoot::DisabledFc) {
            let ptr_ty = self.types.intern(&LirType::Ptr {
                space: PtrSpace::Null,
            });
            let cid = add_const(
                self.types,
                self.consts,
                &LirType::Ptr {
                    space: PtrSpace::Null,
                },
                &LirConst::Null,
            );
            let ssa = self.alloc_ssa();
            self.insts.push(EncInst {
                opcode: AIRN_OP_CONST,
                subop: 0,
                result_ssa: ssa,
                type_id: ptr_ty,
                extra: vec![cid],
            });
            return Ok(ssa);
        }
        self.lookup_ssa(lp.val)
    }

    fn prescan_phis_and_allocas(&mut self, blocks: &[LirBlock]) -> Result<(), AirError> {
        for bb in blocks {
            for inst in &bb.insts {
                match inst {
                    LirInst::Alloca {
                        result,
                        local,
                        elem_ty,
                        count,
                    } => {
                        let (es, _) = lir_type_layout(elem_ty);
                        let raw_n = match self.func.consts.get(count) {
                            Some((_, LirConst::Int { value, .. }))
                                if *value <= u64::from(u32::MAX) =>
                            {
                                *value as u32
                            }
                            Some((_, LirConst::Null)) => 0,
                            _ => {
                                return Err(AirError::Unsupported(
                                    "dynamic-size alloca is unsupported in AIRN".to_string(),
                                ));
                            }
                        };
                        let n = raw_n.max(1);
                        let byte_size = es
                            .checked_mul(n)
                            .ok_or_else(|| {
                                AirError::Unsupported("alloca byte size overflow".to_string())
                            })?
                            .max(4);
                        let ety_id = self.types.intern(elem_ty);
                        let dense_lid = self.locals.len() as u32;
                        self.locals.push([dense_lid, ety_id, n, byte_size]);
                        self.local_id_map.insert(local.0, dense_lid);
                        let lptr_ty = LirType::Ptr {
                            space: PtrSpace::Local,
                        };
                        let ptr_ty = self.types.intern(&lptr_ty);
                        let ssa = self.alloc_ssa_for(*result, &lptr_ty);
                        self.insts.push(EncInst {
                            opcode: AIRN_OP_ALLOCA,
                            subop: 0,
                            result_ssa: ssa,
                            type_id: ptr_ty,
                            extra: vec![dense_lid],
                        });
                    }
                    LirInst::Phi { result, ty, .. } => {
                        let ty_id = self.types.intern(ty);
                        let pid = self.phis.len() as u32;
                        self.phis.push([pid, ty_id]);
                        self.phi_val_to_id.insert(*result, pid);
                    }
                    LirInst::If {
                        then_blocks,
                        else_blocks,
                        ..
                    } => {
                        self.prescan_phis_and_allocas(then_blocks)?;
                        self.prescan_phis_and_allocas(else_blocks)?;
                    }
                    LirInst::Switch {
                        cases,
                        default_blocks,
                        ..
                    } => {
                        for (_, cb) in cases {
                            self.prescan_phis_and_allocas(cb)?;
                        }
                        self.prescan_phis_and_allocas(default_blocks)?;
                    }
                    LirInst::Loop { body, .. } => {
                        self.prescan_phis_and_allocas(body)?;
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    fn prescan_escaped_vals(&mut self, blocks: &[LirBlock]) {
        let mut def_info: HashMap<LirValId, (u32, LirType)> = HashMap::new();
        for (&vid, ty) in &self.val_types {
            def_info.insert(vid, (0, ty.clone()));
        }
        let mut scopes = vec![0u32];
        let mut next_s = 1u32;
        Self::collect_def_scopes(blocks, &mut scopes, &mut next_s, &mut def_info);
        let mut scopes2 = vec![0u32];
        let mut next_s2 = 1u32;
        self.collect_escaped_uses(blocks, &mut scopes2, &mut next_s2, &def_info);
    }

    fn collect_def_scopes(
        blocks: &[LirBlock],
        scopes: &mut Vec<u32>,
        next_s: &mut u32,
        out: &mut HashMap<LirValId, (u32, LirType)>,
    ) {
        let cur = *scopes.last().unwrap_or(&0);
        for bb in blocks {
            for inst in &bb.insts {
                if let Some((vid, ty)) = inst_def_val_and_ty(inst, out) {
                    out.insert(vid, (cur, ty));
                }
                match inst {
                    LirInst::If {
                        then_blocks,
                        else_blocks,
                        ..
                    } => {
                        let ts = *next_s;
                        *next_s += 1;
                        scopes.push(ts);
                        Self::collect_def_scopes(then_blocks, scopes, next_s, out);
                        if !else_blocks.is_empty() {
                            let es = *next_s;
                            *next_s += 1;
                            *scopes.last_mut().unwrap() = es;
                            Self::collect_def_scopes(else_blocks, scopes, next_s, out);
                        }
                        scopes.pop();
                    }
                    LirInst::Loop { body, .. } => {
                        let ls = *next_s;
                        *next_s += 1;
                        scopes.push(ls);
                        Self::collect_def_scopes(body, scopes, next_s, out);
                        scopes.pop();
                    }
                    LirInst::Switch {
                        cases,
                        default_blocks,
                        ..
                    } => {
                        let ss = *next_s;
                        *next_s += 1;
                        scopes.push(ss);
                        for (_, cb) in cases {
                            let cs = *next_s;
                            *next_s += 1;
                            *scopes.last_mut().unwrap() = cs;
                            Self::collect_def_scopes(cb, scopes, next_s, out);
                        }
                        if !default_blocks.is_empty() {
                            let ds = *next_s;
                            *next_s += 1;
                            *scopes.last_mut().unwrap() = ds;
                            Self::collect_def_scopes(default_blocks, scopes, next_s, out);
                        }
                        scopes.pop();
                    }
                    _ => {}
                }
            }
        }
    }

    fn collect_escaped_uses(
        &mut self,
        blocks: &[LirBlock],
        scopes: &mut Vec<u32>,
        next_s: &mut u32,
        def_info: &HashMap<LirValId, (u32, LirType)>,
    ) {
        for bb in blocks {
            for inst in &bb.insts {
                let mut uses = Vec::new();
                collect_inst_uses(inst, &mut uses);
                for u in uses {
                    if self.phi_val_to_id.contains_key(&u) || self.escaped_phi.contains_key(&u) {
                        continue;
                    }
                    if let Some(&(dscope, ref dty)) = def_info.get(&u) {
                        if !scopes.contains(&dscope) {
                            let ty_id = self.types.intern(dty);
                            let pid = self.phis.len() as u32;
                            self.phis.push([pid, ty_id]);
                            self.escaped_phi.insert(u, (pid, dty.clone()));
                        }
                    }
                }
                match inst {
                    LirInst::If {
                        then_blocks,
                        else_blocks,
                        ..
                    } => {
                        let ts = *next_s;
                        *next_s += 1;
                        scopes.push(ts);
                        self.collect_escaped_uses(then_blocks, scopes, next_s, def_info);
                        if !else_blocks.is_empty() {
                            let es = *next_s;
                            *next_s += 1;
                            *scopes.last_mut().unwrap() = es;
                            self.collect_escaped_uses(else_blocks, scopes, next_s, def_info);
                        }
                        scopes.pop();
                    }
                    LirInst::Loop { body, .. } => {
                        let ls = *next_s;
                        *next_s += 1;
                        scopes.push(ls);
                        self.collect_escaped_uses(body, scopes, next_s, def_info);
                        scopes.pop();
                    }
                    LirInst::Switch {
                        cases,
                        default_blocks,
                        ..
                    } => {
                        let ss = *next_s;
                        *next_s += 1;
                        scopes.push(ss);
                        for (_, cb) in cases {
                            let cs = *next_s;
                            *next_s += 1;
                            *scopes.last_mut().unwrap() = cs;
                            self.collect_escaped_uses(cb, scopes, next_s, def_info);
                        }
                        if !default_blocks.is_empty() {
                            let ds = *next_s;
                            *next_s += 1;
                            *scopes.last_mut().unwrap() = ds;
                            self.collect_escaped_uses(default_blocks, scopes, next_s, def_info);
                        }
                        scopes.pop();
                    }
                    _ => {}
                }
            }
        }
    }

    fn emit_blocks(&mut self, blocks: &[LirBlock]) -> Result<(), AirError> {
        for bb in blocks {
            for inst in &bb.insts {
                self.emit_inst(inst)?;
                if let Some((vid, _)) = inst_def_val_and_ty(inst, &HashMap::new()) {
                    if let Some(&ssa) = self.ssa_map.get(&vid) {
                        self.maybe_spill_escaped(vid, ssa);
                    }
                }
            }
        }
        Ok(())
    }

    fn emit_inst(&mut self, inst: &LirInst) -> Result<(), AirError> {
        match inst {
            LirInst::Nop | LirInst::Alloca { .. } => Ok(()),
            LirInst::Const { result, ty, value } => {
                let cid = add_const(self.types, self.consts, ty, value);
                let ty_id = self.types.intern(ty);
                let ssa = self.alloc_ssa_for(*result, ty);
                self.insts.push(EncInst {
                    opcode: AIRN_OP_CONST,
                    subop: 0,
                    result_ssa: ssa,
                    type_id: ty_id,
                    extra: vec![cid],
                });
                Ok(())
            }
            LirInst::BinOp {
                result,
                ty,
                op,
                lhs,
                rhs,
            } => {
                let l = self.lookup_ssa(*lhs)?;
                let r = self.lookup_ssa(*rhs)?;
                let ty_id = self.types.intern(ty);
                let ssa = self.alloc_ssa_for(*result, ty);
                self.insts.push(EncInst {
                    opcode: AIRN_OP_BINOP,
                    subop: encode_binop(*op),
                    result_ssa: ssa,
                    type_id: ty_id,
                    extra: vec![l, r],
                });
                Ok(())
            }
            LirInst::UnOp {
                result,
                ty,
                operand,
                ..
            } => {
                let o = self.lookup_ssa(*operand)?;
                let ty_id = self.types.intern(ty);
                let ssa = self.alloc_ssa_for(*result, ty);
                self.insts.push(EncInst {
                    opcode: AIRN_OP_UNOP,
                    subop: 0,
                    result_ssa: ssa,
                    type_id: ty_id,
                    extra: vec![o],
                });
                Ok(())
            }
            LirInst::Cast {
                result,
                ty,
                op,
                operand,
            } => {
                let o = self.lookup_ssa(*operand)?;
                let ty_id = self.types.intern(ty);
                let ssa = self.alloc_ssa_for(*result, ty);
                self.insts.push(EncInst {
                    opcode: AIRN_OP_CAST,
                    subop: encode_cast(*op),
                    result_ssa: ssa,
                    type_id: ty_id,
                    extra: vec![o],
                });
                Ok(())
            }
            LirInst::Cmp {
                result,
                pred,
                lhs,
                rhs,
            } => {
                let l = self.lookup_ssa(*lhs)?;
                let r = self.lookup_ssa(*rhs)?;
                let cmp_ty = match self.val_types.get(lhs) {
                    Some(LirType::Vec { len, .. }) => LirType::Vec {
                        elem: Arc::new(LirType::Bool),
                        len: *len,
                    },
                    _ => LirType::Bool,
                };
                let bool_ty = self.types.intern(&cmp_ty);
                let ssa = self.alloc_ssa_for(*result, &cmp_ty);
                self.insts.push(EncInst {
                    opcode: AIRN_OP_CMP,
                    subop: encode_cmp(*pred),
                    result_ssa: ssa,
                    type_id: bool_ty,
                    extra: vec![l, r],
                });
                Ok(())
            }
            LirInst::Select {
                result,
                ty,
                cond,
                true_val,
                false_val,
            } => {
                let c = self.lookup_ssa(*cond)?;
                let t = self.lookup_ssa(*true_val)?;
                let f = self.lookup_ssa(*false_val)?;
                let ty_id = self.types.intern(ty);
                let ssa = self.alloc_ssa_for(*result, ty);
                self.insts.push(EncInst {
                    opcode: AIRN_OP_SELECT,
                    subop: 0,
                    result_ssa: ssa,
                    type_id: ty_id,
                    extra: vec![c, t, f],
                });
                Ok(())
            }
            LirInst::Load {
                result,
                ty,
                ptr,
                align,
                atomic,
                ..
            } => {
                let p = self.lookup_ptr_ssa(ptr)?;
                let (rk, rid) = encode_root(ptr.root, &self.local_id_map);
                let ty_id = self.types.intern(ty);
                let ssa = self.alloc_ssa_for(*result, ty);
                self.insts.push(EncInst {
                    opcode: AIRN_OP_LOAD,
                    subop: u16::from(*atomic),
                    result_ssa: ssa,
                    type_id: ty_id,
                    extra: vec![
                        p,
                        encode_space(ptr.space),
                        rk,
                        rid,
                        ptr.align_mul.max(*align).max(1),
                        ptr.align_off,
                        encode_access(ptr.access),
                    ],
                });
                Ok(())
            }
            LirInst::Store {
                ptr,
                val,
                align,
                atomic,
                ..
            } => {
                let p = self.lookup_ptr_ssa(ptr)?;
                let v = self.lookup_ssa(*val)?;
                let (rk, rid) = encode_root(ptr.root, &self.local_id_map);
                self.insts.push(EncInst {
                    opcode: AIRN_OP_STORE,
                    subop: u16::from(*atomic),
                    result_ssa: AIRN_NO_SSA,
                    type_id: self.void_ty,
                    extra: vec![
                        p,
                        v,
                        encode_space(ptr.space),
                        rk,
                        rid,
                        ptr.align_mul.max(*align).max(1),
                        ptr.align_off,
                        encode_access(ptr.access),
                    ],
                });
                Ok(())
            }
            LirInst::AtomicRmw {
                result,
                ty,
                op,
                ptr,
                val,
                ..
            } => {
                let p = self.lookup_ptr_ssa(ptr)?;
                let v = self.lookup_ssa(*val)?;
                let (rk, rid) = encode_root(ptr.root, &self.local_id_map);
                let ty_id = self.types.intern(ty);
                let ssa = self.alloc_ssa_for(*result, ty);
                self.insts.push(EncInst {
                    opcode: AIRN_OP_ATOMIC_RMW,
                    subop: encode_atomic_rmw(*op),
                    result_ssa: ssa,
                    type_id: ty_id,
                    extra: vec![
                        p,
                        v,
                        encode_space(ptr.space),
                        rk,
                        rid,
                        ptr.align_mul.max(4),
                        ptr.align_off,
                        encode_access(ptr.access),
                    ],
                });
                Ok(())
            }
            LirInst::AtomicCas {
                result,
                ty,
                ptr,
                expected_ptr,
                desired,
                ..
            } => {
                let p = self.lookup_ptr_ssa(ptr)?;
                let ep = self.lookup_ptr_ssa(expected_ptr)?;
                let des = self.lookup_ssa(*desired)?;
                let (rk, rid) = encode_root(ptr.root, &self.local_id_map);
                // Apple AIR atomic cmpxchg returns i32 (0 = success, 1 = failure).
                let u32_ty = LirType::Int {
                    bits: 32,
                    signed: false,
                };
                let rc_ty = self.types.intern(&u32_ty);
                let _ = self.types.intern(ty);
                let ssa = self.alloc_ssa_for(*result, &u32_ty);
                self.insts.push(EncInst {
                    opcode: AIRN_OP_ATOMIC_CAS,
                    subop: 0,
                    result_ssa: ssa,
                    type_id: rc_ty,
                    extra: vec![
                        p,
                        ep,
                        des,
                        encode_space(ptr.space),
                        rk,
                        rid,
                        ptr.align_mul.max(4),
                        ptr.align_off,
                    ],
                });
                Ok(())
            }
            LirInst::MemCopy {
                dst,
                src,
                len,
                is_memmove,
            } => {
                let d = self.lookup_ptr_ssa(dst)?;
                let s = self.lookup_ptr_ssa(src)?;
                self.insts.push(EncInst {
                    opcode: AIRN_OP_MEMCOPY,
                    subop: 0,
                    result_ssa: AIRN_NO_SSA,
                    type_id: self.void_ty,
                    extra: vec![d, s, *len, u32::from(*is_memmove)],
                });
                Ok(())
            }
            LirInst::MemSet { dst, byte_val, len } => {
                let d = self.lookup_ptr_ssa(dst)?;
                let b = self.lookup_ssa(*byte_val)?;
                self.insts.push(EncInst {
                    opcode: AIRN_OP_MEMSET,
                    subop: 0,
                    result_ssa: AIRN_NO_SSA,
                    type_id: self.void_ty,
                    extra: vec![d, b, *len],
                });
                Ok(())
            }
            LirInst::MathOp {
                result,
                ty,
                op,
                args,
            } => {
                let mut eargs = Vec::with_capacity(args.len());
                for &a in args {
                    eargs.push(self.lookup_ssa(a)?);
                }
                let ty_id = self.types.intern(ty);
                let ssa = self.alloc_ssa_for(*result, ty);
                let subop = encode_math(*op)?;
                self.insts.push(EncInst {
                    opcode: AIRN_OP_MATH,
                    subop,
                    result_ssa: ssa,
                    type_id: ty_id,
                    extra: eargs,
                });
                Ok(())
            }
            LirInst::ReadBuiltin {
                result,
                ty,
                builtin,
            } => {
                let ty_id = self.types.intern(ty);
                let ssa = self.alloc_ssa_for(*result, ty);
                self.insts.push(EncInst {
                    opcode: AIRN_OP_READ_BUILTIN,
                    subop: 0,
                    result_ssa: ssa,
                    type_id: ty_id,
                    extra: vec![encode_builtin(*builtin)?],
                });
                Ok(())
            }
            LirInst::ReadFuncConst {
                result,
                ty,
                spec_id,
            } => {
                let ty_id = self.types.intern(ty);
                let ssa = self.alloc_ssa_for(*result, ty);
                if let Some(bound) = self.options.function_constants.get(spec_id) {
                    let lc = func_const_to_lir_const(bound, ty);
                    let cid = add_const(self.types, self.consts, ty, &lc);
                    self.insts.push(EncInst {
                        opcode: AIRN_OP_CONST,
                        subop: 0,
                        result_ssa: ssa,
                        type_id: ty_id,
                        extra: vec![cid],
                    });
                } else {
                    self.insts.push(EncInst {
                        opcode: AIRN_OP_READ_FUNC_CONST,
                        subop: 0,
                        result_ssa: ssa,
                        type_id: ty_id,
                        extra: vec![*spec_id],
                    });
                }
                Ok(())
            }
            LirInst::Fence => {
                self.insts.push(EncInst {
                    opcode: AIRN_OP_FENCE,
                    subop: 0,
                    result_ssa: AIRN_NO_SSA,
                    type_id: self.void_ty,
                    extra: Vec::new(),
                });
                Ok(())
            }
            LirInst::Gep {
                result,
                base,
                source_elem_ty,
                source_elem_size,
                indices,
            } => {
                let bp = self.lookup_ptr_ssa(base)?;
                let sty_id = self.types.intern(source_elem_ty);
                let mut extra = Vec::with_capacity(3 + indices.len());
                extra.push(bp);
                extra.push(sty_id);
                extra.push(*source_elem_size);
                for &idx in indices {
                    extra.push(self.lookup_ssa(idx)?);
                }
                let gptr_ty = LirType::Ptr { space: base.space };
                let ptr_ty = self.types.intern(&gptr_ty);
                let ssa = self.alloc_ssa_for(*result, &gptr_ty);
                self.insts.push(EncInst {
                    opcode: AIRN_OP_GEP,
                    subop: 0,
                    result_ssa: ssa,
                    type_id: ptr_ty,
                    extra,
                });
                Ok(())
            }
            LirInst::ExtractElement {
                result,
                ty,
                vec,
                index,
            } => {
                let v = self.lookup_ssa(*vec)?;
                let i = self.lookup_ssa(*index)?;
                let ty_id = self.types.intern(ty);
                let ssa = self.alloc_ssa_for(*result, ty);
                self.insts.push(EncInst {
                    opcode: AIRN_OP_EXTRACT_ELEM,
                    subop: 0,
                    result_ssa: ssa,
                    type_id: ty_id,
                    extra: vec![v, i],
                });
                Ok(())
            }
            LirInst::InsertElement {
                result,
                ty,
                vec,
                elem,
                index,
            } => {
                let v = self.lookup_ssa(*vec)?;
                let e = self.lookup_ssa(*elem)?;
                let i = self.lookup_ssa(*index)?;
                let ty_id = self.types.intern(ty);
                let ssa = self.alloc_ssa_for(*result, ty);
                self.insts.push(EncInst {
                    opcode: AIRN_OP_INSERT_ELEM,
                    subop: 0,
                    result_ssa: ssa,
                    type_id: ty_id,
                    extra: vec![v, e, i],
                });
                Ok(())
            }
            LirInst::ShuffleVector {
                result,
                ty,
                v1,
                v2,
                mask,
            } => {
                let a = self.lookup_ssa(*v1)?;
                let b = self.lookup_ssa(*v2)?;
                let m = self.lookup_ssa(*mask)?;
                let ty_id = self.types.intern(ty);
                let ssa = self.alloc_ssa_for(*result, ty);
                self.insts.push(EncInst {
                    opcode: AIRN_OP_SHUFFLE_VEC,
                    subop: 0,
                    result_ssa: ssa,
                    type_id: ty_id,
                    extra: vec![a, b, m],
                });
                Ok(())
            }
            LirInst::ExtractValue {
                result,
                ty,
                agg,
                indices,
            } => {
                let a = self.lookup_ssa(*agg)?;
                let mut extra = Vec::with_capacity(1 + indices.len());
                extra.push(a);
                extra.extend_from_slice(indices);
                let ty_id = self.types.intern(ty);
                let ssa = self.alloc_ssa_for(*result, ty);
                self.insts.push(EncInst {
                    opcode: AIRN_OP_EXTRACT_VAL,
                    subop: 0,
                    result_ssa: ssa,
                    type_id: ty_id,
                    extra,
                });
                Ok(())
            }
            LirInst::InsertValue {
                result,
                ty,
                agg,
                elem,
                indices,
            } => {
                let a = self.lookup_ssa(*agg)?;
                let e = self.lookup_ssa(*elem)?;
                let mut extra = Vec::with_capacity(2 + indices.len());
                extra.push(a);
                extra.push(e);
                extra.extend_from_slice(indices);
                let ty_id = self.types.intern(ty);
                let ssa = self.alloc_ssa_for(*result, ty);
                self.insts.push(EncInst {
                    opcode: AIRN_OP_INSERT_VAL,
                    subop: 0,
                    result_ssa: ssa,
                    type_id: ty_id,
                    extra,
                });
                Ok(())
            }
            LirInst::Freeze { result, ty, val } => {
                let v = self.lookup_ssa(*val)?;
                let ty_id = self.types.intern(ty);
                let ssa = self.alloc_ssa_for(*result, ty);
                self.insts.push(EncInst {
                    opcode: AIRN_OP_FREEZE,
                    subop: 0,
                    result_ssa: ssa,
                    type_id: ty_id,
                    extra: vec![v],
                });
                Ok(())
            }
            LirInst::Barrier { scope, flags } => {
                let sc = match scope {
                    LirBarrierScope::Workgroup => 0u16,
                    LirBarrierScope::Subgroup => 1u16,
                };
                let (fk, fv) = match flags {
                    LirBarrierFlags::Const(c) => (0u32, *c),
                    LirBarrierFlags::Dynamic(v) => (1u32, self.lookup_ssa(*v)?),
                };
                self.insts.push(EncInst {
                    opcode: AIRN_OP_BARRIER,
                    subop: sc,
                    result_ssa: AIRN_NO_SSA,
                    type_id: self.void_ty,
                    extra: vec![fk, fv],
                });
                Ok(())
            }
            LirInst::SubgroupOp {
                result,
                ty,
                scope,
                kind,
                args,
            } => {
                let sc = match scope {
                    LirSubgroupScope::Simd => 0u32,
                    LirSubgroupScope::Quad => 1u32,
                };
                let mut extra = Vec::with_capacity(1 + args.len());
                extra.push(sc);
                for &a in args {
                    extra.push(self.lookup_ssa(a)?);
                }
                let ty_id = self.types.intern(ty);
                let res_ssa = match result {
                    Some(r) => self.alloc_ssa_for(*r, ty),
                    None => AIRN_NO_SSA,
                };
                self.insts.push(EncInst {
                    opcode: AIRN_OP_SUBGROUP,
                    subop: encode_subgroup(*kind),
                    result_ssa: res_ssa,
                    type_id: ty_id,
                    extra,
                });
                Ok(())
            }
            LirInst::Phi { result, ty, .. } => {
                let pid = self
                    .phi_val_to_id
                    .get(result)
                    .copied()
                    .ok_or_else(|| AirError::Lower("unregistered PHI node".to_string()))?;
                let ty_id = self.types.intern(ty);
                let ssa = self.alloc_ssa_for(*result, ty);
                self.insts.push(EncInst {
                    opcode: AIRN_OP_PHI_READ,
                    subop: 0,
                    result_ssa: ssa,
                    type_id: ty_id,
                    extra: vec![pid],
                });
                Ok(())
            }
            LirInst::PhiCopy { dst, src } => {
                let Some(&pid) = self.phi_val_to_id.get(dst) else {
                    return Ok(());
                };
                let s = self.lookup_ssa(*src)?;
                self.insts.push(EncInst {
                    opcode: AIRN_OP_PHI_WRITE,
                    subop: 0,
                    result_ssa: AIRN_NO_SSA,
                    type_id: self.void_ty,
                    extra: vec![pid, s],
                });
                Ok(())
            }
            LirInst::If {
                cond,
                then_blocks,
                else_blocks,
            } => {
                let c = self.lookup_ssa(*cond)?;
                self.insts.push(EncInst {
                    opcode: AIRN_OP_IF_BEGIN,
                    subop: 0,
                    result_ssa: AIRN_NO_SSA,
                    type_id: self.void_ty,
                    extra: vec![c],
                });
                let ts = self.next_scope_id;
                self.next_scope_id += 1;
                self.scope_stack.push(ts);
                self.emit_blocks(then_blocks)?;
                if !else_blocks.is_empty() {
                    self.insts.push(EncInst {
                        opcode: AIRN_OP_ELSE,
                        subop: 0,
                        result_ssa: AIRN_NO_SSA,
                        type_id: self.void_ty,
                        extra: Vec::new(),
                    });
                    let es = self.next_scope_id;
                    self.next_scope_id += 1;
                    *self.scope_stack.last_mut().unwrap() = es;
                    self.emit_blocks(else_blocks)?;
                }
                self.scope_stack.pop();
                self.insts.push(EncInst {
                    opcode: AIRN_OP_IF_END,
                    subop: 0,
                    result_ssa: AIRN_NO_SSA,
                    type_id: self.void_ty,
                    extra: Vec::new(),
                });
                Ok(())
            }
            LirInst::Loop { body, .. } => {
                self.insts.push(EncInst {
                    opcode: AIRN_OP_LOOP_BEGIN,
                    subop: 0,
                    result_ssa: AIRN_NO_SSA,
                    type_id: self.void_ty,
                    extra: Vec::new(),
                });
                let ls = self.next_scope_id;
                self.next_scope_id += 1;
                self.scope_stack.push(ls);
                self.emit_blocks(body)?;
                self.scope_stack.pop();
                self.insts.push(EncInst {
                    opcode: AIRN_OP_LOOP_END,
                    subop: 0,
                    result_ssa: AIRN_NO_SSA,
                    type_id: self.void_ty,
                    extra: Vec::new(),
                });
                Ok(())
            }
            LirInst::Switch {
                cond,
                cases,
                default_blocks,
            } => {
                let c = self.lookup_ssa(*cond)?;
                self.insts.push(EncInst {
                    opcode: AIRN_OP_SWITCH_BEGIN,
                    subop: 0,
                    result_ssa: AIRN_NO_SSA,
                    type_id: self.void_ty,
                    extra: vec![c],
                });
                let ss = self.next_scope_id;
                self.next_scope_id += 1;
                self.scope_stack.push(ss);
                for (vals, cblocks) in cases {
                    let mut extra = Vec::with_capacity(vals.len() * 2);
                    for &v in vals {
                        extra.push(v as u32);
                        extra.push((v >> 32) as u32);
                    }
                    self.insts.push(EncInst {
                        opcode: AIRN_OP_SWITCH_CASE,
                        subop: 0,
                        result_ssa: AIRN_NO_SSA,
                        type_id: self.void_ty,
                        extra,
                    });
                    let cs = self.next_scope_id;
                    self.next_scope_id += 1;
                    *self.scope_stack.last_mut().unwrap() = cs;
                    self.emit_blocks(cblocks)?;
                }
                if !default_blocks.is_empty() {
                    self.insts.push(EncInst {
                        opcode: AIRN_OP_SWITCH_DEFAULT,
                        subop: 0,
                        result_ssa: AIRN_NO_SSA,
                        type_id: self.void_ty,
                        extra: Vec::new(),
                    });
                    let ds = self.next_scope_id;
                    self.next_scope_id += 1;
                    *self.scope_stack.last_mut().unwrap() = ds;
                    self.emit_blocks(default_blocks)?;
                }
                self.scope_stack.pop();
                self.insts.push(EncInst {
                    opcode: AIRN_OP_SWITCH_END,
                    subop: 0,
                    result_ssa: AIRN_NO_SSA,
                    type_id: self.void_ty,
                    extra: Vec::new(),
                });
                Ok(())
            }
            LirInst::Break => {
                self.insts.push(EncInst {
                    opcode: AIRN_OP_BREAK,
                    subop: 0,
                    result_ssa: AIRN_NO_SSA,
                    type_id: self.void_ty,
                    extra: Vec::new(),
                });
                Ok(())
            }
            LirInst::Continue => {
                self.insts.push(EncInst {
                    opcode: AIRN_OP_CONTINUE,
                    subop: 0,
                    result_ssa: AIRN_NO_SSA,
                    type_id: self.void_ty,
                    extra: Vec::new(),
                });
                Ok(())
            }
            LirInst::Return { val } => {
                let extra = match val {
                    Some(v) => vec![self.lookup_ssa(*v)?],
                    None => Vec::new(),
                };
                self.insts.push(EncInst {
                    opcode: AIRN_OP_RETURN,
                    subop: 0,
                    result_ssa: AIRN_NO_SSA,
                    type_id: self.void_ty,
                    extra,
                });
                Ok(())
            }
            LirInst::Unreachable => {
                self.insts.push(EncInst {
                    opcode: AIRN_OP_UNREACHABLE,
                    subop: 0,
                    result_ssa: AIRN_NO_SSA,
                    type_id: self.void_ty,
                    extra: Vec::new(),
                });
                Ok(())
            }
            LirInst::Discard
            | LirInst::Call { .. }
            | LirInst::VftCall { .. }
            | LirInst::Derivative { .. }
            | LirInst::TexSample { .. }
            | LirInst::TexRead { .. }
            | LirInst::TexWrite { .. }
            | LirInst::TexQuery { .. }
            | LirInst::SaturatingCast { .. }
            | LirInst::RayQueryInit { .. }
            | LirInst::RayQueryProceed { .. }
            | LirInst::RayQueryConfirm { .. }
            | LirInst::RayQueryTerminate { .. }
            | LirInst::RayQueryGet { .. }
            | LirInst::MatrixFill { .. }
            | LirInst::MatrixLoad { .. }
            | LirInst::MatrixStore { .. }
            | LirInst::MatrixMad { .. } => Err(AirError::Unsupported(format!(
                "instruction {inst:?} is unsupported in AIRN v1 compute"
            ))),
        }
    }
}

fn inst_def_val_and_ty(
    inst: &LirInst,
    known: &HashMap<LirValId, (u32, LirType)>,
) -> Option<(LirValId, LirType)> {
    match inst {
        LirInst::Const { result, ty, .. }
        | LirInst::BinOp { result, ty, .. }
        | LirInst::UnOp { result, ty, .. }
        | LirInst::Cast { result, ty, .. }
        | LirInst::Select { result, ty, .. }
        | LirInst::Load { result, ty, .. }
        | LirInst::AtomicRmw { result, ty, .. }
        | LirInst::MathOp { result, ty, .. }
        | LirInst::ReadBuiltin { result, ty, .. }
        | LirInst::ReadFuncConst { result, ty, .. }
        | LirInst::ExtractElement { result, ty, .. }
        | LirInst::InsertElement { result, ty, .. }
        | LirInst::ShuffleVector { result, ty, .. }
        | LirInst::ExtractValue { result, ty, .. }
        | LirInst::InsertValue { result, ty, .. }
        | LirInst::Freeze { result, ty, .. }
        | LirInst::Phi { result, ty, .. } => Some((*result, ty.clone())),
        LirInst::Cmp { result, lhs, .. } => {
            let ty = match known.get(lhs) {
                Some((_, LirType::Vec { len, .. })) => LirType::Vec {
                    elem: Arc::new(LirType::Bool),
                    len: *len,
                },
                _ => LirType::Bool,
            };
            Some((*result, ty))
        }
        LirInst::AtomicCas { result, .. } => Some((
            *result,
            LirType::Int {
                bits: 32,
                signed: false,
            },
        )),
        LirInst::Gep { result, base, .. } => Some((*result, LirType::Ptr { space: base.space })),
        LirInst::SubgroupOp {
            result: Some(r),
            ty,
            ..
        } => Some((*r, ty.clone())),
        _ => None,
    }
}

fn collect_inst_uses(inst: &LirInst, out: &mut Vec<LirValId>) {
    match inst {
        LirInst::BinOp { lhs, rhs, .. } | LirInst::Cmp { lhs, rhs, .. } => {
            out.push(*lhs);
            out.push(*rhs);
        }
        LirInst::UnOp { operand, .. } | LirInst::Cast { operand, .. } => out.push(*operand),
        LirInst::Select {
            cond,
            true_val,
            false_val,
            ..
        } => {
            out.push(*cond);
            out.push(*true_val);
            out.push(*false_val);
        }
        LirInst::Load { ptr, .. } => out.push(ptr.val),
        LirInst::Store { ptr, val, .. } | LirInst::AtomicRmw { ptr, val, .. } => {
            out.push(ptr.val);
            out.push(*val);
        }
        LirInst::AtomicCas {
            ptr,
            expected_ptr,
            desired,
            ..
        } => {
            out.push(ptr.val);
            out.push(expected_ptr.val);
            out.push(*desired);
        }
        LirInst::MemCopy { dst, src, .. } => {
            out.push(dst.val);
            out.push(src.val);
        }
        LirInst::MemSet { dst, byte_val, .. } => {
            out.push(dst.val);
            out.push(*byte_val);
        }
        LirInst::MathOp { args, .. } | LirInst::SubgroupOp { args, .. } => {
            out.extend_from_slice(args);
        }
        LirInst::Gep { base, indices, .. } => {
            out.push(base.val);
            out.extend_from_slice(indices);
        }
        LirInst::ExtractElement { vec, index, .. } => {
            out.push(*vec);
            out.push(*index);
        }
        LirInst::InsertElement {
            vec, elem, index, ..
        } => {
            out.push(*vec);
            out.push(*elem);
            out.push(*index);
        }
        LirInst::ShuffleVector { v1, v2, mask, .. } => {
            out.push(*v1);
            out.push(*v2);
            out.push(*mask);
        }
        LirInst::ExtractValue { agg, .. } => out.push(*agg),
        LirInst::InsertValue { agg, elem, .. } => {
            out.push(*agg);
            out.push(*elem);
        }
        LirInst::Freeze { val, .. } => out.push(*val),
        LirInst::Barrier {
            flags: LirBarrierFlags::Dynamic(v),
            ..
        } => out.push(*v),
        LirInst::PhiCopy { src, .. } => out.push(*src),
        LirInst::If { cond, .. } | LirInst::Switch { cond, .. } => out.push(*cond),
        LirInst::Return { val: Some(v) } => out.push(*v),
        _ => {}
    }
}
