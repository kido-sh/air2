// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Public compatibility facade re-exporting the modular AIR-to-Naga lowering pipeline.

pub use crate::lower::{
    lower_kernel, lower_shader, BufferBindingInfo, CompileOptions, ImmediateBufferInfo,
    LoweredKernel, MAX_IMMEDIATE_BYTES,
};

pub(crate) use crate::lower::{
    add_type, for_each_inst_operand, sanitize_ident, to_vec_size, ByteOffset, LowerCtx, PtrBase,
    PtrInfo,
};
