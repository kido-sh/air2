// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Push-constant root descriptor and PhysicalStorageBuffer64 Root Block loaders.
//!
//! Layout contract:
//! - PushConstant block (16 bytes at offset 0):
//!   `{ uint64_t root_va; uint32_t num_buffers; uint32_t flags; }`
//! - Read-only Root Block at `root_va` (1296 bytes, 64B-aligned to 1344B):
//!   - `buffers[32]` @ 0..1024: `{ uint64_t host_va; uint64_t byte_len; uint32_t access; uint32_t _pad[3]; }`
//!   - `tg_base[32]` @ 1024..1152: `uint32_t` byte offset per dynamic threadgroup slot
//!   - `tg_len[32]`  @ 1152..1280: `uint32_t` byte length per dynamic threadgroup slot
//!   - `grid_size[3]` @ 1280..1292: `uint32_t` threads_per_grid
//!   - `tg_total_bytes` @ 1292..1296: `uint32_t` total dynamic TG allocation

use air2_core::graphics_ir::ShaderStageKind;
use air2_core::{
    ROOT_BLOCK_BUF_STRIDE, ROOT_BLOCK_GRID_SIZE_OFF, ROOT_BLOCK_TG_BASE_OFF, ROOT_BLOCK_TG_LEN_OFF,
    ROOT_BLOCK_TG_TOTAL_OFF, ROOT_PUSH_FLAG_HAS_TG_BASES, ROOT_PUSH_FRAGMENT_OFF,
    ROOT_PUSH_VERTEX_OFF, ROOT_VA_DIR_COMPUTE_OFF, ROOT_VA_DIR_FRAGMENT_OFF,
    ROOT_VA_DIR_VERTEX_OFF,
};

use crate::spv::{
    push_inst, Id, SpvBuilder, DEC_BLOCK, DEC_OFFSET, MEM_ACCESS_ALIGNED, OP_ACCESS_CHAIN,
    OP_BITCAST, OP_BITWISE_AND, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_COMPOSITE_CONSTRUCT,
    OP_COMPOSITE_EXTRACT, OP_CONVERT_U_TO_PTR, OP_I_ADD, OP_I_NOT_EQUAL, OP_LABEL, OP_LOAD,
    OP_LOGICAL_AND, OP_SELECTION_MERGE, OP_STORE, OP_U_LESS_THAN, OP_VARIABLE, SC_FUNCTION,
    SC_PHYSICAL_STORAGE_BUFFER, SC_PUSH_CONSTANT,
};

/// Compute push-constant `flags` bit indicating a chunked dispatch (`num_workgroups` at
/// push offset 32 overrides hardware `NumWorkgroups`; `wg_base`/`gid_base` at 16/48 must
/// always be populated with 0 on non-chunked dispatches).
pub const ROOT_FLAG_CHUNKED_DISPATCH: u32 = 1 << 1;

const _: () = assert!(ROOT_BLOCK_GRID_SIZE_OFF.is_multiple_of(16));

#[derive(Debug, Clone, Copy)]
pub struct RootPushBlock {
    pub var_id: Id,
    pub is_compute: bool,
    pub ty_u64: Id,
    pub ty_u32: Id,
    pub ty_uvec2: Id,
    pub ty_uvec3: Id,
    pub ty_uvec4: Id,
    pub ptr_pc_u64: Id,
    pub ptr_pc_u32: Id,
    pub ptr_pc_uvec3: Id,
    pub ptr_phys_u64: Id,
    pub ptr_phys_u32: Id,
    pub ptr_phys_uvec4: Id,
}

#[derive(Debug, Clone, Copy)]
pub struct LoadedPushRoot {
    pub root_va: Id,
    pub num_buffers: Id,
    pub flags: Id,
}

#[derive(Debug, Clone, Copy)]
pub struct LoadedBufDesc {
    pub base_va: Id,
    pub byte_len: Id,
    pub access: Id,
}

#[derive(Debug, Clone, Copy)]
pub struct LoadedTgDesc {
    pub tg_base: Id,
    pub tg_len: Id,
}

#[derive(Debug, Clone, Copy)]
pub struct LoadedVaDir {
    pub table_base: Id,
    pub count: Id,
}

impl RootPushBlock {
    pub fn declare(b: &mut SpvBuilder) -> Self {
        Self::declare_for_stage(b, ShaderStageKind::Compute)
    }

    pub fn declare_for_stage(b: &mut SpvBuilder, stage: ShaderStageKind) -> Self {
        let is_compute = stage == ShaderStageKind::Compute;
        let base_off = match stage {
            ShaderStageKind::Compute | ShaderStageKind::Vertex => ROOT_PUSH_VERTEX_OFF,
            ShaderStageKind::Fragment => ROOT_PUSH_FRAGMENT_OFF,
        };
        let ty_u64 = b.ty_u64();
        let ty_u32 = b.ty_u32();
        let ty_uvec2 = b.ty_vec(ty_u32, 2);
        let ty_uvec3 = b.ty_vec(ty_u32, 3);
        let ty_uvec4 = b.ty_vec(ty_u32, 4);
        let st_ty = if is_compute {
            let st = b.ty_struct_unique(&[ty_u64, ty_u32, ty_u32, ty_uvec3, ty_uvec3, ty_uvec3]);
            b.decorate(st, DEC_BLOCK, &[]);
            b.member_decorate(st, 0, DEC_OFFSET, &[base_off]);
            b.member_decorate(st, 1, DEC_OFFSET, &[base_off + 8]);
            b.member_decorate(st, 2, DEC_OFFSET, &[base_off + 12]);
            b.member_decorate(st, 3, DEC_OFFSET, &[base_off + 16]);
            b.member_decorate(st, 4, DEC_OFFSET, &[base_off + 32]);
            b.member_decorate(st, 5, DEC_OFFSET, &[base_off + 48]);
            b.name(st, "RootPushBlock");
            b.member_name(st, 0, "root_va");
            b.member_name(st, 1, "num_buffers");
            b.member_name(st, 2, "flags");
            b.member_name(st, 3, "wg_base");
            b.member_name(st, 4, "num_workgroups");
            b.member_name(st, 5, "gid_base");
            st
        } else {
            let st = b.ty_struct_unique(&[ty_u64, ty_u32, ty_u32]);
            b.decorate(st, DEC_BLOCK, &[]);
            b.member_decorate(st, 0, DEC_OFFSET, &[base_off]);
            b.member_decorate(st, 1, DEC_OFFSET, &[base_off + 8]);
            b.member_decorate(st, 2, DEC_OFFSET, &[base_off + 12]);
            b.name(st, "RootPushBlock");
            b.member_name(st, 0, "root_va");
            b.member_name(st, 1, "num_buffers");
            b.member_name(st, 2, "flags");
            st
        };

        let ptr_st = b.ty_ptr(SC_PUSH_CONSTANT, st_ty);
        let var_id = b.global_var(ptr_st, SC_PUSH_CONSTANT, None);
        b.name(var_id, "root_push");

        let ptr_pc_u64 = b.ty_ptr(SC_PUSH_CONSTANT, ty_u64);
        let ptr_pc_u32 = b.ty_ptr(SC_PUSH_CONSTANT, ty_u32);
        let ptr_pc_uvec3 = b.ty_ptr(SC_PUSH_CONSTANT, ty_uvec3);
        let ptr_phys_u64 = b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, ty_u64);
        let ptr_phys_u32 = b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, ty_u32);
        let ptr_phys_uvec4 = b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, ty_uvec4);

        Self {
            var_id,
            is_compute,
            ty_u64,
            ty_u32,
            ty_uvec2,
            ty_uvec3,
            ty_uvec4,
            ptr_pc_u64,
            ptr_pc_u32,
            ptr_pc_uvec3,
            ptr_phys_u64,
            ptr_phys_u32,
            ptr_phys_uvec4,
        }
    }

    fn load_pc_uvec3(&self, b: &mut SpvBuilder, body: &mut Vec<u32>, member: u32) -> Id {
        debug_assert!(self.is_compute);
        let c_mem = b.const_u32(member);
        let ptr = b.alloc_id();
        push_inst(
            body,
            OP_ACCESS_CHAIN,
            &[self.ptr_pc_uvec3, ptr, self.var_id, c_mem],
        );
        let val = b.alloc_id();
        push_inst(body, OP_LOAD, &[self.ty_uvec3, val, ptr]);
        val
    }

    pub fn emit_load_wg_base(&self, b: &mut SpvBuilder, body: &mut Vec<u32>) -> Id {
        self.load_pc_uvec3(b, body, 3)
    }

    pub fn emit_load_num_workgroups(&self, b: &mut SpvBuilder, body: &mut Vec<u32>) -> Id {
        self.load_pc_uvec3(b, body, 4)
    }

    pub fn emit_load_gid_base(&self, b: &mut SpvBuilder, body: &mut Vec<u32>) -> Id {
        self.load_pc_uvec3(b, body, 5)
    }

    pub fn emit_load_push_root(&self, b: &mut SpvBuilder, body: &mut Vec<u32>) -> LoadedPushRoot {
        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c2 = b.const_u32(2);

        let p_va = b.alloc_id();
        push_inst(
            body,
            OP_ACCESS_CHAIN,
            &[self.ptr_pc_u64, p_va, self.var_id, c0],
        );
        let root_va = b.alloc_id();
        push_inst(body, OP_LOAD, &[self.ty_u64, root_va, p_va]);

        let p_nb = b.alloc_id();
        push_inst(
            body,
            OP_ACCESS_CHAIN,
            &[self.ptr_pc_u32, p_nb, self.var_id, c1],
        );
        let num_buffers = b.alloc_id();
        push_inst(body, OP_LOAD, &[self.ty_u32, num_buffers, p_nb]);

        let p_fl = b.alloc_id();
        push_inst(
            body,
            OP_ACCESS_CHAIN,
            &[self.ptr_pc_u32, p_fl, self.var_id, c2],
        );
        let flags = b.alloc_id();
        push_inst(body, OP_LOAD, &[self.ty_u32, flags, p_fl]);

        LoadedPushRoot {
            root_va,
            num_buffers,
            flags,
        }
    }

    /// Emit guarded load of `RootBlock.buffers[slot]` into `{base_va, byte_len, access}`.
    /// Unbound slots (`slot >= num_buffers` or `root_va == 0`) yield `{0, 0, 0}`.
    pub fn emit_load_buffer_desc(
        &self,
        b: &mut SpvBuilder,
        vars: &mut Vec<u32>,
        body: &mut Vec<u32>,
        root: LoadedPushRoot,
        slot: u32,
    ) -> LoadedBufDesc {
        let ty_bool = b.ty_bool();
        let ptr_fn_u64 = b.ty_ptr(SC_FUNCTION, self.ty_u64);
        let ptr_fn_u32 = b.ty_ptr(SC_FUNCTION, self.ty_u32);
        let c0_u64 = b.const_u64(0);
        let c0_u32 = b.const_u32(0);

        let v_va = b.alloc_id();
        let v_len = b.alloc_id();
        let v_acc = b.alloc_id();
        push_inst(vars, OP_VARIABLE, &[ptr_fn_u64, v_va, SC_FUNCTION]);
        push_inst(vars, OP_VARIABLE, &[ptr_fn_u64, v_len, SC_FUNCTION]);
        push_inst(vars, OP_VARIABLE, &[ptr_fn_u32, v_acc, SC_FUNCTION]);

        push_inst(body, OP_STORE, &[v_va, c0_u64]);
        push_inst(body, OP_STORE, &[v_len, c0_u64]);
        push_inst(body, OP_STORE, &[v_acc, c0_u32]);

        let c_slot = b.const_u32(slot);
        let ok_slot = b.alloc_id();
        push_inst(
            body,
            OP_U_LESS_THAN,
            &[ty_bool, ok_slot, c_slot, root.num_buffers],
        );
        let ok_root = b.alloc_id();
        push_inst(
            body,
            OP_I_NOT_EQUAL,
            &[ty_bool, ok_root, root.root_va, c0_u64],
        );
        let cond = b.alloc_id();
        push_inst(body, OP_LOGICAL_AND, &[ty_bool, cond, ok_slot, ok_root]);

        let lbl_then = b.alloc_id();
        let lbl_merge = b.alloc_id();
        push_inst(body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
        push_inst(body, OP_BRANCH_CONDITIONAL, &[cond, lbl_then, lbl_merge]);

        push_inst(body, OP_LABEL, &[lbl_then]);
        // Load (base_va, byte_len) as a single 128-bit uvec4 (Aligned 16) so Mesa vectorizes
        // Root Block header fetches into one 128-bit load (e.g., ldg.u32 ..., 4 on Turnip).
        let base_off = u64::from(slot) * u64::from(ROOT_BLOCK_BUF_STRIDE);
        let (va_val, len_val) = self.load_phys_u64_pair_aligned16(b, body, root.root_va, base_off);
        let acc_val = self.load_phys_u32(b, body, root.root_va, base_off + 16);
        push_inst(body, OP_STORE, &[v_va, va_val]);
        push_inst(body, OP_STORE, &[v_len, len_val]);
        push_inst(body, OP_STORE, &[v_acc, acc_val]);
        push_inst(body, OP_BRANCH, &[lbl_merge]);

        push_inst(body, OP_LABEL, &[lbl_merge]);
        let base_va = b.alloc_id();
        let byte_len = b.alloc_id();
        let access = b.alloc_id();
        push_inst(body, OP_LOAD, &[self.ty_u64, base_va, v_va]);
        push_inst(body, OP_LOAD, &[self.ty_u64, byte_len, v_len]);
        push_inst(body, OP_LOAD, &[self.ty_u32, access, v_acc]);

        LoadedBufDesc {
            base_va,
            byte_len,
            access,
        }
    }

    /// Emit guarded load of `RootBlock.tg_base[slot]` and `tg_len[slot]`.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_load_tg_slot_desc(
        &self,
        b: &mut SpvBuilder,
        vars: &mut Vec<u32>,
        body: &mut Vec<u32>,
        root: LoadedPushRoot,
        slot: u32,
        fallback_base: u32,
        fallback_len: u32,
    ) -> LoadedTgDesc {
        let ty_bool = b.ty_bool();
        let ptr_fn_u32 = b.ty_ptr(SC_FUNCTION, self.ty_u32);
        let c0_u64 = b.const_u64(0);
        let c0_u32 = b.const_u32(0);
        let c_fb_base = b.const_u32(fallback_base);
        let c_fb_len = b.const_u32(fallback_len);

        let v_base = b.alloc_id();
        let v_len = b.alloc_id();
        push_inst(vars, OP_VARIABLE, &[ptr_fn_u32, v_base, SC_FUNCTION]);
        push_inst(vars, OP_VARIABLE, &[ptr_fn_u32, v_len, SC_FUNCTION]);
        push_inst(body, OP_STORE, &[v_base, c_fb_base]);
        push_inst(body, OP_STORE, &[v_len, c_fb_len]);

        let c_flag = b.const_u32(ROOT_PUSH_FLAG_HAS_TG_BASES);
        let masked = b.alloc_id();
        push_inst(
            body,
            OP_BITWISE_AND,
            &[self.ty_u32, masked, root.flags, c_flag],
        );
        let has_tg = b.alloc_id();
        push_inst(body, OP_I_NOT_EQUAL, &[ty_bool, has_tg, masked, c0_u32]);
        let ok_root = b.alloc_id();
        push_inst(
            body,
            OP_I_NOT_EQUAL,
            &[ty_bool, ok_root, root.root_va, c0_u64],
        );
        let cond = b.alloc_id();
        push_inst(body, OP_LOGICAL_AND, &[ty_bool, cond, has_tg, ok_root]);

        let lbl_then = b.alloc_id();
        let lbl_merge = b.alloc_id();
        push_inst(body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
        push_inst(body, OP_BRANCH_CONDITIONAL, &[cond, lbl_then, lbl_merge]);

        push_inst(body, OP_LABEL, &[lbl_then]);
        let off_base = u64::from(ROOT_BLOCK_TG_BASE_OFF) + u64::from(slot) * 4;
        let off_len = u64::from(ROOT_BLOCK_TG_LEN_OFF) + u64::from(slot) * 4;
        let bval = self.load_phys_u32(b, body, root.root_va, off_base);
        let lval = self.load_phys_u32(b, body, root.root_va, off_len);
        push_inst(body, OP_STORE, &[v_base, bval]);
        push_inst(body, OP_STORE, &[v_len, lval]);
        push_inst(body, OP_BRANCH, &[lbl_merge]);

        push_inst(body, OP_LABEL, &[lbl_merge]);
        let tg_base = b.alloc_id();
        let tg_len = b.alloc_id();
        push_inst(body, OP_LOAD, &[self.ty_u32, tg_base, v_base]);
        push_inst(body, OP_LOAD, &[self.ty_u32, tg_len, v_len]);
        LoadedTgDesc { tg_base, tg_len }
    }

    /// Emit guarded load of `RootBlock.tg_total_bytes`, defaulting to `fallback_bytes`.
    pub fn emit_load_tg_total_bytes(
        &self,
        b: &mut SpvBuilder,
        vars: &mut Vec<u32>,
        body: &mut Vec<u32>,
        root: LoadedPushRoot,
        fallback_bytes: Id,
    ) -> Id {
        let ty_bool = b.ty_bool();
        let ptr_fn_u32 = b.ty_ptr(SC_FUNCTION, self.ty_u32);
        let c0_u64 = b.const_u64(0);
        let c0_u32 = b.const_u32(0);

        let v_tot = b.alloc_id();
        push_inst(vars, OP_VARIABLE, &[ptr_fn_u32, v_tot, SC_FUNCTION]);
        push_inst(body, OP_STORE, &[v_tot, fallback_bytes]);

        let c_flag = b.const_u32(ROOT_PUSH_FLAG_HAS_TG_BASES);
        let masked = b.alloc_id();
        push_inst(
            body,
            OP_BITWISE_AND,
            &[self.ty_u32, masked, root.flags, c_flag],
        );
        let has_tg = b.alloc_id();
        push_inst(body, OP_I_NOT_EQUAL, &[ty_bool, has_tg, masked, c0_u32]);
        let ok_root = b.alloc_id();
        push_inst(
            body,
            OP_I_NOT_EQUAL,
            &[ty_bool, ok_root, root.root_va, c0_u64],
        );
        let cond = b.alloc_id();
        push_inst(body, OP_LOGICAL_AND, &[ty_bool, cond, has_tg, ok_root]);

        let lbl_then = b.alloc_id();
        let lbl_merge = b.alloc_id();
        push_inst(body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
        push_inst(body, OP_BRANCH_CONDITIONAL, &[cond, lbl_then, lbl_merge]);

        push_inst(body, OP_LABEL, &[lbl_then]);
        let tval = self.load_phys_u32(b, body, root.root_va, u64::from(ROOT_BLOCK_TG_TOTAL_OFF));
        push_inst(body, OP_STORE, &[v_tot, tval]);
        push_inst(body, OP_BRANCH, &[lbl_merge]);

        push_inst(body, OP_LABEL, &[lbl_merge]);
        let out = b.alloc_id();
        push_inst(body, OP_LOAD, &[self.ty_u32, out, v_tot]);
        out
    }

    /// Emit guarded load of `RootBlock.grid_size[0..3]` as `uvec3`.
    pub fn emit_load_grid_size(
        &self,
        b: &mut SpvBuilder,
        vars: &mut Vec<u32>,
        body: &mut Vec<u32>,
        root: LoadedPushRoot,
    ) -> Id {
        let ty_bool = b.ty_bool();
        let ty_uvec3 = b.ty_vec(self.ty_u32, 3);
        let ptr_fn_v3 = b.ty_ptr(SC_FUNCTION, ty_uvec3);
        let c0_u64 = b.const_u64(0);
        let c0_v3 = b.const_null(ty_uvec3);

        let v_gs = b.alloc_id();
        push_inst(vars, OP_VARIABLE, &[ptr_fn_v3, v_gs, SC_FUNCTION]);
        push_inst(body, OP_STORE, &[v_gs, c0_v3]);

        let ok_root = b.alloc_id();
        push_inst(
            body,
            OP_I_NOT_EQUAL,
            &[ty_bool, ok_root, root.root_va, c0_u64],
        );

        let lbl_then = b.alloc_id();
        let lbl_merge = b.alloc_id();
        push_inst(body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
        push_inst(body, OP_BRANCH_CONDITIONAL, &[ok_root, lbl_then, lbl_merge]);

        push_inst(body, OP_LABEL, &[lbl_then]);
        // grid_size shares a 16B-aligned slot with tg_total_bytes (lane 3, unused here).
        let v4 = self.load_phys_uvec4_aligned16(
            b,
            body,
            root.root_va,
            u64::from(ROOT_BLOCK_GRID_SIZE_OFF),
        );
        let gx = b.alloc_id();
        let gy = b.alloc_id();
        let gz = b.alloc_id();
        push_inst(body, OP_COMPOSITE_EXTRACT, &[self.ty_u32, gx, v4, 0]);
        push_inst(body, OP_COMPOSITE_EXTRACT, &[self.ty_u32, gy, v4, 1]);
        push_inst(body, OP_COMPOSITE_EXTRACT, &[self.ty_u32, gz, v4, 2]);
        let vec_id = b.alloc_id();
        push_inst(
            body,
            OP_COMPOSITE_CONSTRUCT,
            &[ty_uvec3, vec_id, gx, gy, gz],
        );
        push_inst(body, OP_STORE, &[v_gs, vec_id]);
        push_inst(body, OP_BRANCH, &[lbl_merge]);

        push_inst(body, OP_LABEL, &[lbl_merge]);
        let out = b.alloc_id();
        push_inst(body, OP_LOAD, &[ty_uvec3, out, v_gs]);
        out
    }

    /// Emit guarded 128-bit load of the Root Block v2 Guest-VA table directory descriptor
    /// `{ uint64_t table_device_base; uint32_t count; uint32_t reserved_zero; }` at stage offset
    /// `1296` (Compute), `1312` (Vertex), or `1328` (Fragment).
    pub fn emit_load_va_table_dir(
        &self,
        b: &mut SpvBuilder,
        vars: &mut Vec<u32>,
        body: &mut Vec<u32>,
        root: LoadedPushRoot,
        stage: ShaderStageKind,
    ) -> LoadedVaDir {
        let dir_off = match stage {
            ShaderStageKind::Compute => u64::from(ROOT_VA_DIR_COMPUTE_OFF),
            ShaderStageKind::Vertex => u64::from(ROOT_VA_DIR_VERTEX_OFF),
            ShaderStageKind::Fragment => u64::from(ROOT_VA_DIR_FRAGMENT_OFF),
        };
        let ty_bool = b.ty_bool();
        let ptr_fn_u64 = b.ty_ptr(SC_FUNCTION, self.ty_u64);
        let ptr_fn_u32 = b.ty_ptr(SC_FUNCTION, self.ty_u32);
        let c0_u64 = b.const_u64(0);
        let c0_u32 = b.const_u32(0);

        let v_base = b.alloc_id();
        let v_cnt = b.alloc_id();
        push_inst(vars, OP_VARIABLE, &[ptr_fn_u64, v_base, SC_FUNCTION]);
        push_inst(vars, OP_VARIABLE, &[ptr_fn_u32, v_cnt, SC_FUNCTION]);
        push_inst(body, OP_STORE, &[v_base, c0_u64]);
        push_inst(body, OP_STORE, &[v_cnt, c0_u32]);

        let ok_root = b.alloc_id();
        push_inst(
            body,
            OP_I_NOT_EQUAL,
            &[ty_bool, ok_root, root.root_va, c0_u64],
        );

        let lbl_then = b.alloc_id();
        let lbl_merge = b.alloc_id();
        push_inst(body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
        push_inst(body, OP_BRANCH_CONDITIONAL, &[ok_root, lbl_then, lbl_merge]);

        push_inst(body, OP_LABEL, &[lbl_then]);
        let (base_val, count_val) =
            self.load_phys_u64_u32_aligned16(b, body, root.root_va, dir_off);
        push_inst(body, OP_STORE, &[v_base, base_val]);
        push_inst(body, OP_STORE, &[v_cnt, count_val]);
        push_inst(body, OP_BRANCH, &[lbl_merge]);

        push_inst(body, OP_LABEL, &[lbl_merge]);
        let table_base = b.alloc_id();
        let count = b.alloc_id();
        push_inst(body, OP_LOAD, &[self.ty_u64, table_base, v_base]);
        push_inst(body, OP_LOAD, &[self.ty_u32, count, v_cnt]);
        LoadedVaDir { table_base, count }
    }

    fn load_phys_uvec4_aligned16(
        &self,
        b: &mut SpvBuilder,
        body: &mut Vec<u32>,
        base_va: Id,
        byte_off: u64,
    ) -> Id {
        debug_assert_eq!(byte_off % 16, 0);
        let addr = if byte_off == 0 {
            base_va
        } else {
            let c_off = b.const_u64(byte_off);
            let res = b.alloc_id();
            push_inst(body, OP_I_ADD, &[self.ty_u64, res, base_va, c_off]);
            res
        };
        let ptr = b.alloc_id();
        push_inst(body, OP_CONVERT_U_TO_PTR, &[self.ptr_phys_uvec4, ptr, addr]);
        let v4 = b.alloc_id();
        push_inst(
            body,
            OP_LOAD,
            &[self.ty_uvec4, v4, ptr, MEM_ACCESS_ALIGNED, 16],
        );
        v4
    }

    fn load_phys_u64_u32_aligned16(
        &self,
        b: &mut SpvBuilder,
        body: &mut Vec<u32>,
        base_va: Id,
        byte_off: u64,
    ) -> (Id, Id) {
        let v4 = self.load_phys_uvec4_aligned16(b, body, base_va, byte_off);
        let x = b.alloc_id();
        let y = b.alloc_id();
        let z = b.alloc_id();
        push_inst(body, OP_COMPOSITE_EXTRACT, &[self.ty_u32, x, v4, 0]);
        push_inst(body, OP_COMPOSITE_EXTRACT, &[self.ty_u32, y, v4, 1]);
        push_inst(body, OP_COMPOSITE_EXTRACT, &[self.ty_u32, z, v4, 2]);
        let xy = b.alloc_id();
        push_inst(body, OP_COMPOSITE_CONSTRUCT, &[self.ty_uvec2, xy, x, y]);
        let first = b.alloc_id();
        push_inst(body, OP_BITCAST, &[self.ty_u64, first, xy]);
        (first, z)
    }

    fn load_phys_u64_pair_aligned16(
        &self,
        b: &mut SpvBuilder,
        body: &mut Vec<u32>,
        base_va: Id,
        byte_off: u64,
    ) -> (Id, Id) {
        let v4 = self.load_phys_uvec4_aligned16(b, body, base_va, byte_off);
        let x = b.alloc_id();
        let y = b.alloc_id();
        let z = b.alloc_id();
        let w = b.alloc_id();
        push_inst(body, OP_COMPOSITE_EXTRACT, &[self.ty_u32, x, v4, 0]);
        push_inst(body, OP_COMPOSITE_EXTRACT, &[self.ty_u32, y, v4, 1]);
        push_inst(body, OP_COMPOSITE_EXTRACT, &[self.ty_u32, z, v4, 2]);
        push_inst(body, OP_COMPOSITE_EXTRACT, &[self.ty_u32, w, v4, 3]);
        let xy = b.alloc_id();
        let zw = b.alloc_id();
        push_inst(body, OP_COMPOSITE_CONSTRUCT, &[self.ty_uvec2, xy, x, y]);
        push_inst(body, OP_COMPOSITE_CONSTRUCT, &[self.ty_uvec2, zw, z, w]);
        let first = b.alloc_id();
        let second = b.alloc_id();
        push_inst(body, OP_BITCAST, &[self.ty_u64, first, xy]);
        push_inst(body, OP_BITCAST, &[self.ty_u64, second, zw]);
        (first, second)
    }

    #[allow(dead_code)]
    pub(crate) fn load_phys_u64(
        &self,
        b: &mut SpvBuilder,
        body: &mut Vec<u32>,
        base_va: Id,
        byte_off: u64,
    ) -> Id {
        let addr = if byte_off == 0 {
            base_va
        } else {
            let c_off = b.const_u64(byte_off);
            let res = b.alloc_id();
            push_inst(body, OP_I_ADD, &[self.ty_u64, res, base_va, c_off]);
            res
        };
        let ptr = b.alloc_id();
        push_inst(body, OP_CONVERT_U_TO_PTR, &[self.ptr_phys_u64, ptr, addr]);
        let val = b.alloc_id();
        push_inst(
            body,
            OP_LOAD,
            &[self.ty_u64, val, ptr, MEM_ACCESS_ALIGNED, 8],
        );
        val
    }

    fn load_phys_u32(
        &self,
        b: &mut SpvBuilder,
        body: &mut Vec<u32>,
        base_va: Id,
        byte_off: u64,
    ) -> Id {
        let addr = if byte_off == 0 {
            base_va
        } else {
            let c_off = b.const_u64(byte_off);
            let res = b.alloc_id();
            push_inst(body, OP_I_ADD, &[self.ty_u64, res, base_va, c_off]);
            res
        };
        let ptr = b.alloc_id();
        push_inst(body, OP_CONVERT_U_TO_PTR, &[self.ptr_phys_u32, ptr, addr]);
        let val = b.alloc_id();
        push_inst(
            body,
            OP_LOAD,
            &[self.ty_u32, val, ptr, MEM_ACCESS_ALIGNED, 4],
        );
        val
    }
}
