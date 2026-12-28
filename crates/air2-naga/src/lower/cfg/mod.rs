// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Structured CFG lowering, SSA/alloca prescan, i64 liveness, predication,
//! state machines, and PHI edges.

mod alloca_slots;
mod emit;
mod i64_liveness;
mod predication;
mod prescan;
