// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Backend-agnostic canonical LIR structures, pointer provenance types, lowering options,
//! and the [`LirEmitter`] trait for pluggable shader emitters.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use air2_core::air_ir::{AirBuiltin, AtomicRmwOp, BlockId, FunctionConstantValue};
use air2_core::caps::{SubgroupMatrixTier, TargetCaps};
use air2_core::error::AirError;
use air2_core::graphics_ir::{InterpolationMode, SamplingMode, ShaderStageKind, StageOutputKind};

use crate::air_util::{
    DEFAULT_MAX_WORKGROUP_BYTES, DEF_DYN_TG_BYTES, DEF_WG_SIZE, HARD_MAX_WORKGROUP_BYTES,
    MAX_IMMEDIATE_BYTES,
};
use crate::lir_graphics::{
    LirDerivAxis, LirDerivControl, LirGraphicsMeta, LirSampleLod, LirTexQueryKind,
};

/// Opaque identifier for a root binding or module-level resource in canonical LIR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RootId(pub u32);

/// Opaque identifier for a function-local stack allocation (`alloca` / ray query) in LIR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocalId(pub u32);

/// Opaque identifier for an SSA value inside a [`LirFunc`] or module constant pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LirValId(pub u32);

/// Target pointer lowering model selected by a backend emitter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PointerModel {
    /// Bindful descriptor indexing (WebGPU WGSL, GLSL, bindful Vulkan SPIR-V).
    #[default]
    Bindful,
    /// Native 64-bit `PhysicalStorageBuffer64` / `64bit_global` device addresses.
    Physical64,
    /// Split 2x32-bit physical device addresses (e.g. V3DV `2x32bit_global`).
    Physical2x32,
}

/// Logical address space of a canonical LIR pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PtrSpace {
    Device,
    Constant,
    Immediate,
    Workgroup,
    PrivateConst,
    Local,
    Image,
    Sampler,
    AccelStruct,
    RayQuery,
    FuncConst,
    Null,
}

/// Canonical pointer root provenance used by [`LirPtr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PtrRoot {
    Arg(RootId),
    Global(RootId),
    Local(LocalId),
    Table(u32),
    /// Index into [`LirModule::select_roots`] listing all candidate roots.
    Select(u32),
    /// Physical address without a single static bindful root (only valid under `Physical*` models).
    Flat,
    FuncConst(u32),
    DisabledFc,
    Null,
}

/// Memory access capability of a canonical LIR pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PtrAccess {
    ReadOnly,
    ReadWrite,
    Atomic,
}

/// Element layout of a storage buffer binding selected by alignment & access analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StorageElemKind {
    /// Generic byte/word-addressable `array<u32>` (4-byte stride; always sound).
    U32,
    /// Provably 8-byte-aligned `array<vec2<u32>>` (8-byte stride).
    Vec2U32,
    /// Provably 16-byte-aligned `array<vec4<u32>>` (16-byte stride).
    Vec4U32,
    /// Native 2-byte-aligned `array<f16>` (2-byte stride; requires `has_float16 && has_storage_16bit`).
    F16,
}

/// Backend-agnostic backing storage classification for a pointer value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PtrBase {
    Storage {
        root: RootId,
        atomic: bool,
        read_only: bool,
        elem: StorageElemKind,
    },
    Immediate {
        root: RootId,
        num_words: u32,
    },
    Workgroup {
        root: RootId,
        atomic: bool,
    },
    PrivateConst {
        root: RootId,
    },
    Local {
        local: LocalId,
    },
    LocalArg {
        root: RootId,
        num_words: u32,
    },
    Texture {
        root: RootId,
    },
    Sampler {
        root: RootId,
    },
    AccelStruct {
        root: RootId,
    },
    RayQuery {
        local: LocalId,
    },
    FuncConst(u32),
    /// Buffer argument disabled by a `[[function_constant(P)]]` predicate evaluating to false.
    DisabledFc,
    Null,
    /// Dynamically selected pointer whose runtime backing set is interned under table index `id`.
    Multi(u32),
}

/// Byte offset carried by a tracked pointer, parameterized by the backend expression handle type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ByteOffset<E = LirValId> {
    Const(i64),
    /// Byte offset equal to `word_idx * 4` (guaranteed 4-byte aligned, avoids `* 4 >> 2`).
    WordDynamic(E),
    Dynamic(E),
}

/// Tracked pointer value pairing a backing base, byte offset, and optional multi-origin tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PtrInfo<B = PtrBase, E = LirValId> {
    pub base: B,
    pub offset: ByteOffset<E>,
    /// Runtime candidate-base index (`u32`) when `base` is multi-origin.
    pub tag: Option<E>,
}

impl<B, E> PtrInfo<B, E> {
    pub const fn single(base: B, offset: ByteOffset<E>) -> Self {
        Self {
            base,
            offset,
            tag: None,
        }
    }

    pub const fn with_tag(base: B, offset: ByteOffset<E>, tag: E) -> Self {
        Self {
            base,
            offset,
            tag: Some(tag),
        }
    }

    pub fn with_offset(self, offset: ByteOffset<E>) -> Self {
        Self {
            base: self.base,
            offset,
            tag: self.tag,
        }
    }
}

/// Monotone constant-offset lattice for pointer provenance analysis.
/// Absence in a map represents lattice bottom (not yet observed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConstOffset {
    /// Every observed definition or store carries this exact signed byte offset.
    Const(i64),
    /// Multiple distinct offsets, runtime offset, or clobbered storage.
    Dynamic,
}

impl ConstOffset {
    pub fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Const(a), Self::Const(b)) if a == b => Self::Const(a),
            _ => Self::Dynamic,
        }
    }
}

/// Element scalar type of a canonical 8x8 cooperative/simdgroup matrix value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LirMatrixElem {
    F16,
    BF16,
    F32,
}

/// Canonical backend-agnostic type in LIR.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum LirType {
    Void,
    Bool,
    Int { bits: u8, signed: bool },
    F16,
    BF16,
    F32,
    F64,
    Vec { elem: Arc<LirType>, len: u8 },
    Array { elem: Arc<LirType>, len: u32 },
    Struct { fields: Arc<[LirType]>, packed: bool },
    Ptr { space: PtrSpace },
    Matrix8x8 { elem: LirMatrixElem },
    Opaque,
}

/// Canonical pointer descriptor carrying the SSA pointer value, provenance, and alignment proof.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LirPtr {
    /// SSA pointer value producing this address (arg, global, alloca, GEP, select, phi, or cast).
    pub val: LirValId,
    pub space: PtrSpace,
    pub root: PtrRoot,
    /// Constant byte offset from the root when statically known (`Some(0)` for unmodified roots),
    /// or `None` when dynamically computed by `Gep` instructions.
    pub const_offset: Option<i64>,
    /// Guaranteed alignment divisor (power of two, `>= 1`).
    pub align_mul: u32,
    /// Constant byte remainder modulo `align_mul` (`0..align_mul`).
    pub align_off: u32,
    pub access: PtrAccess,
}

/// Canonical reflection metadata for a dynamic Metal `[[threadgroup(slot)]]` parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LirTgSlot {
    /// Metal `[[threadgroup(slot)]]` index.
    pub slot: u32,
    /// Pointee element size in bytes (`0` if opaque with no statically observable access type).
    pub elem_size: u32,
    /// Pointee element alignment in bytes (power of two, `>= 1`).
    pub elem_align: u32,
    /// Allocated workgroup byte budget for this slot under current lowering options.
    pub alloc_bytes: u32,
    /// True when this slot requires atomic 32-bit backing (atomics or unaligned/sub-word stores).
    pub atomic: bool,
}

/// Canonical resource binding descriptor in a [`LirModule`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LirBinding {
    pub root: RootId,
    pub group: u32,
    pub binding: u32,
    pub space: PtrSpace,
    pub read_only: bool,
    pub atomic: bool,
    pub elem_kind: StorageElemKind,
    /// Populated with the 4-byte-aligned size when promoted to Immediate / PushConstant.
    pub immediate_bytes: Option<u32>,
    /// True when full-use provenance proves this buffer can bind as a Set 0 Push-Descriptor SSBO
    /// under `VK_EXT_robustness2` (`robustBufferAccess2`).
    pub push_ssbo_eligible: bool,
}

/// Canonical scalar, aggregate, or global-address constant in LIR.
#[derive(Debug, Clone, PartialEq)]
pub enum LirConst {
    Bool(bool),
    Int { bits: u8, value: u64 },
    F16(u16),
    BF16(u16),
    F32(f32),
    F64(f64),
    Null,
    Undef,
    Aggregate(Vec<LirConst>),
    /// Raw packed scalar words from LLVM `ConstantDataArray`/`ConstantDataVector`.
    Data(Vec<u64>),
    /// Constant pointer referencing a module global root plus constant byte offset.
    GlobalAddr { root: RootId, byte_offset: i64 },
}

/// Module-level global variable declaration (workgroup shared memory or constant lookup table).
#[derive(Debug, Clone, PartialEq)]
pub struct LirGlobal {
    pub root: RootId,
    pub value: LirValId,
    pub name: String,
    pub space: PtrSpace,
    pub ty: LirType,
    pub byte_size: u32,
    pub align: u32,
    pub atomic: bool,
    pub init: Option<LirConst>,
}

/// Role of a function parameter in canonical LIR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LirParamKind {
    /// Ordinary helper parameter.
    Plain,
    /// Shader builtin input (`[[thread_position_in_grid]]`, `[[position]]`, etc.).
    Builtin(AirBuiltin),
    /// Active descriptor binding root (`LirModule::bindings`).
    Binding(RootId),
    /// Dynamic Metal `[[threadgroup(slot)]]` shared-memory pointer parameter and its root ID.
    TgSlot { slot: u32, root: RootId },
    /// Vertex stage-in attribute (`[[attribute(location)]]`).
    VertexInput {
        location: u32,
        is_bool: bool,
        is_signed: bool,
    },
    /// Fragment stage-in varying (`[[user(...)]]`).
    FragmentInput {
        location: u32,
        user_tag: String,
        interpolation: InterpolationMode,
        sampling: SamplingMode,
        is_bool: bool,
        is_int: bool,
        unused: bool,
    },
    /// Fragment render-target color input (`[[color(index)]]`, framebuffer fetch).
    RenderTargetInput {
        index: u32,
        root: RootId,
        is_signed: bool,
        is_int: bool,
    },
    /// Buffer/resource argument statically disabled by a false function-constant predicate or unused.
    DisabledFc,
}

/// Canonical vertex or fragment stage output descriptor in [`LirModule`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LirStageOutput {
    pub field_index: usize,
    pub kind: StageOutputKind,
    /// Assigned Vulkan `@location(N)` for vertex varyings or render targets.
    pub location: Option<u32>,
    /// True when the AIR field is `i1` or `<N x i1>` and must be lowered to `u32` at stage I/O.
    pub is_bool: bool,
    /// True when the AIR field carries a signed Metal integer type name (e.g. `int4`).
    pub is_signed: bool,
    /// True when a scalar `[[clip_distance]]` field must be wrapped into `[f32; 1]`.
    pub wrap_scalar_array: bool,
}

/// Canonical function parameter descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LirParam {
    pub value: LirValId,
    pub ty: LirType,
    pub kind: LirParamKind,
}

/// Canonical binary operation in LIR (zero backend or `"air."` naming).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LirBinOp {
    Add,
    Sub,
    Mul,
    UDiv,
    SDiv,
    URem,
    SRem,
    Shl,
    LShr,
    AShr,
    And,
    Or,
    Xor,
    FAdd,
    FSub,
    FMul,
    FDiv,
    FRem,
}

/// Canonical unary operation in LIR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LirUnOp {
    FNeg,
}

/// Canonical cast operation in LIR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LirCastOp {
    Trunc,
    ZExt,
    SExt,
    FpToUi,
    FpToSi,
    UiToFp,
    SiToFp,
    FpTrunc,
    FpExt,
    BitCast,
    PtrToInt,
    IntToPtr,
    AddrSpaceCast,
}

/// Canonical comparison predicate in LIR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LirCmpPred {
    IEq,
    INe,
    IUgt,
    IUge,
    IUlt,
    IUle,
    ISgt,
    ISge,
    ISlt,
    ISle,
    FFalse,
    FOeq,
    FOgt,
    FOge,
    FOlt,
    FOle,
    FOne,
    FOrd,
    FUno,
    FUeq,
    FUgt,
    FUge,
    FUlt,
    FUle,
    FUne,
    FTrue,
}

/// Synchronization barrier scope in LIR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LirBarrierScope {
    Workgroup,
    Subgroup,
}

/// Memory-fence flags operand for [`LirInst::Barrier`] (Metal `mem_flags` bitmask).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LirBarrierFlags {
    Const(u32),
    Dynamic(LirValId),
}

/// Subgroup execution scope distinguishing SIMD-group vs 4-lane quad operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LirSubgroupScope {
    Simd,
    Quad,
}

/// Exact subgroup operation in canonical LIR (every variant has unambiguous semantics).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LirSubgroupKind {
    Ballot,
    All,
    Any,
    Broadcast,
    BroadcastFirst,
    Shuffle,
    ShuffleUp,
    ShuffleDown,
    ShuffleXor,
    ReduceAdd,
    ReduceMul,
    ReduceSMin,
    ReduceUMin,
    ReduceFMin,
    ReduceSMax,
    ReduceUMax,
    ReduceFMax,
    ReduceAnd,
    ReduceOr,
    ReduceXor,
    PrefixInclusiveAdd,
    PrefixExclusiveAdd,
    PrefixInclusiveMul,
    PrefixExclusiveMul,
}

/// Canonical backend-agnostic math and bit-manipulation operation in LIR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LirMathOp {
    FAbs,
    SAbs,
    FSign,
    SSign,
    Floor,
    Ceil,
    Trunc,
    Round,
    RoundEven,
    Fract,
    Sqrt,
    Rsqrt,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Atan2,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
    Exp,
    Exp2,
    Log,
    Log2,
    Pow,
    Fma,
    FMin,
    FMax,
    SMin,
    SMax,
    UMin,
    UMax,
    FClamp,
    SClamp,
    UClamp,
    Mix,
    Step,
    SmoothStep,
    Saturate,
    IsNan,
    IsInf,
    IsFinite,
    Copysign,
    Clz,
    Ctz,
    PopCount,
    BitReverse,
    Dot,
    Length,
    Normalize,
    Distance,
    Cross,
    Reflect,
    Refract,
    SinPi,
    CosPi,
    TanPi,
    AsinPi,
    AcosPi,
    AtanPi,
    Atan2Pi,
    Mad24,
    Mul24,
    MulHiS,
    MulHiU,
    FMin3,
    FMax3,
    FMedian3,
    SMin3,
    SMax3,
    SMedian3,
    UMin3,
    UMax3,
    UMedian3,
    PackUnorm4x8,
    PackSnorm4x8,
    PackUnorm2x16,
    PackSnorm2x16,
    PackHalf2x16,
    PackUnormRgb565,
    UnpackUnorm4x8,
    UnpackUnorm4x8Srgb,
    UnpackSnorm4x8,
    UnpackUnorm2x16,
    UnpackSnorm2x16,
    UnpackHalf2x16,
    Any,
    All,
    FMod,
    Log10,
    Ldexp,
    Fshl,
    Fshr,
}

/// Canonical instruction in a structured [`LirBlock`] (zero backend or intrinsic string names).
#[derive(Debug, Clone, PartialEq)]
pub enum LirInst {
    Const {
        result: LirValId,
        ty: LirType,
        value: LirConst,
    },
    Alloca {
        result: LirValId,
        local: LocalId,
        elem_ty: LirType,
        count: LirValId,
    },
    BinOp {
        result: LirValId,
        ty: LirType,
        op: LirBinOp,
        lhs: LirValId,
        rhs: LirValId,
    },
    UnOp {
        result: LirValId,
        ty: LirType,
        op: LirUnOp,
        operand: LirValId,
    },
    Cast {
        result: LirValId,
        ty: LirType,
        op: LirCastOp,
        operand: LirValId,
    },
    SaturatingCast {
        result: LirValId,
        ty: LirType,
        src_signed: bool,
        dst_signed: bool,
        operand: LirValId,
    },
    Cmp {
        result: LirValId,
        pred: LirCmpPred,
        lhs: LirValId,
        rhs: LirValId,
    },
    Select {
        result: LirValId,
        ty: LirType,
        cond: LirValId,
        true_val: LirValId,
        false_val: LirValId,
    },
    Load {
        result: LirValId,
        ty: LirType,
        ptr: LirPtr,
        align: u32,
        atomic: bool,
    },
    Store {
        ptr: LirPtr,
        val: LirValId,
        align: u32,
        atomic: bool,
    },
    AtomicRmw {
        result: LirValId,
        ty: LirType,
        op: AtomicRmwOp,
        ptr: LirPtr,
        val: LirValId,
    },
    AtomicCas {
        result: LirValId,
        ty: LirType,
        ptr: LirPtr,
        expected_ptr: LirPtr,
        desired: LirValId,
    },
    MemCopy {
        dst: LirPtr,
        src: LirPtr,
        len: u32,
        is_memmove: bool,
    },
    MemSet {
        dst: LirPtr,
        byte_val: LirValId,
        len: u32,
    },
    MathOp {
        result: LirValId,
        ty: LirType,
        op: LirMathOp,
        args: Vec<LirValId>,
    },
    ReadBuiltin {
        result: LirValId,
        ty: LirType,
        builtin: AirBuiltin,
    },
    ReadFuncConst {
        result: LirValId,
        ty: LirType,
        spec_id: u32,
    },
    Fence,
    Gep {
        result: LirValId,
        base: LirPtr,
        source_elem_ty: LirType,
        source_elem_size: u32,
        indices: Vec<LirValId>,
    },
    ExtractElement {
        result: LirValId,
        ty: LirType,
        vec: LirValId,
        index: LirValId,
    },
    InsertElement {
        result: LirValId,
        ty: LirType,
        vec: LirValId,
        elem: LirValId,
        index: LirValId,
    },
    ShuffleVector {
        result: LirValId,
        ty: LirType,
        v1: LirValId,
        v2: LirValId,
        mask: LirValId,
    },
    ExtractValue {
        result: LirValId,
        ty: LirType,
        agg: LirValId,
        indices: Vec<u32>,
    },
    InsertValue {
        result: LirValId,
        ty: LirType,
        agg: LirValId,
        elem: LirValId,
        indices: Vec<u32>,
    },
    Freeze {
        result: LirValId,
        ty: LirType,
        val: LirValId,
    },
    Barrier {
        scope: LirBarrierScope,
        flags: LirBarrierFlags,
    },
    SubgroupOp {
        result: Option<LirValId>,
        ty: LirType,
        scope: LirSubgroupScope,
        kind: LirSubgroupKind,
        args: Vec<LirValId>,
    },
    Call {
        result: Option<LirValId>,
        ty: LirType,
        callee_idx: usize,
        args: Vec<LirValId>,
    },
    Phi {
        result: LirValId,
        ty: LirType,
        incoming: Vec<(LirValId, BlockId)>,
    },
    /// Edge assignment emitted for a structured CFG `PhiEdge` transition.
    PhiCopy {
        dst: LirValId,
        src: LirValId,
    },
    If {
        cond: LirValId,
        then_blocks: Vec<LirBlock>,
        else_blocks: Vec<LirBlock>,
    },
    Switch {
        cond: LirValId,
        cases: Vec<(Vec<u64>, Vec<LirBlock>)>,
        default_blocks: Vec<LirBlock>,
    },
    Loop {
        header: BlockId,
        body: Vec<LirBlock>,
    },
    Return {
        val: Option<LirValId>,
    },
    Unreachable,
    Break,
    Continue,
    Discard,
    Derivative {
        result: LirValId,
        ty: LirType,
        axis: LirDerivAxis,
        ctrl: LirDerivControl,
        val: LirValId,
    },
    TexSample {
        result: Option<LirValId>,
        ty: LirType,
        tex: LirPtr,
        sampler: LirPtr,
        coord: LirValId,
        array_index: Option<LirValId>,
        depth_ref: Option<LirValId>,
        const_offset: Option<Vec<i32>>,
        lod: LirSampleLod,
        gather_comp: Option<u32>,
        is_depth: bool,
    },
    TexRead {
        result: Option<LirValId>,
        ty: LirType,
        tex: LirPtr,
        coord: LirValId,
        array_index: Option<LirValId>,
        lod: Option<LirValId>,
        sample: Option<LirValId>,
        is_depth: bool,
    },
    TexWrite {
        tex: LirPtr,
        coord: LirValId,
        array_index: Option<LirValId>,
        val: LirValId,
    },
    TexQuery {
        result: LirValId,
        ty: LirType,
        tex: LirPtr,
        kind: LirTexQueryKind,
        lod: Option<LirValId>,
    },
    Nop,
}

/// Basic block of canonical LIR instructions.
#[derive(Debug, Clone, PartialEq)]
pub struct LirBlock {
    pub id: BlockId,
    pub insts: Vec<LirInst>,
}

/// Single lowered function (shader entry point or outlined helper) in canonical LIR.
#[derive(Debug, Clone, PartialEq)]
pub struct LirFunc {
    pub name: String,
    pub stage: Option<ShaderStageKind>,
    pub is_entry: bool,
    pub params: Vec<LirParam>,
    pub ret_ty: LirType,
    /// Per-function self-contained constant pool mapping every referenced constant
    /// [`LirValId`] in this function to its canonical type and value.
    pub consts: BTreeMap<LirValId, (LirType, LirConst)>,
    pub blocks: Vec<LirBlock>,
    pub workgroup_size: [u32; 3],
}

/// Complete backend-agnostic lowered shader module in canonical LIR.
#[derive(Debug, Clone, PartialEq)]
pub struct LirModule {
    pub entry_point: String,
    pub stage: ShaderStageKind,
    pub pointer_model: PointerModel,
    pub workgroup_size: [u32; 3],
    pub bindings: Vec<LirBinding>,
    pub tg_slots: Vec<LirTgSlot>,
    pub stage_outputs: Vec<LirStageOutput>,
    pub graphics: LirGraphicsMeta,
    pub globals: Vec<LirGlobal>,
    /// Candidate root sets referenced by [`PtrRoot::Select`].
    pub select_roots: Vec<Vec<RootId>>,
    pub immediate_slot: Option<(u32, u32)>,
    pub function_constants: Vec<u32>,
    /// Bitmask of Metal `[[buffer(i)]]` slots statically eligible for Set 0 Push-SSBO.
    pub push_ssbo_mask: u32,
    /// Reflection bitmask (`AIR2_SHADER_FLAG_*`) derived from actual shader IR usage.
    pub shader_flags: u32,
    /// True when the shader actually uses subgroup ops, subgroup barriers, or subgroup builtins.
    pub uses_subgroups: bool,
    pub funcs: Vec<LirFunc>,
}

/// Canonical alias for [`LirModule`] consumed by direct backend emitters.
pub type LirProgram = LirModule;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum LayoutCacheKey {
    Vec(usize, u8),
    Array(usize, u32),
    Struct(usize, usize, bool),
}

fn lir_type_layout_cached(
    ty: &LirType,
    cache: &mut HashMap<LayoutCacheKey, (u32, u32)>,
) -> (u32, u32) {
    match ty {
        LirType::Void | LirType::Opaque => (0, 1),
        LirType::Bool => (1, 1),
        LirType::Int { bits, .. } => {
            let bytes = u32::from(*bits).div_ceil(8).max(1);
            let align = bytes.checked_next_power_of_two().unwrap_or(8).min(8);
            let alloc_sz = if bytes <= 8 {
                bytes.checked_next_power_of_two().unwrap_or(8)
            } else {
                bytes
            };
            (alloc_sz, align)
        }
        LirType::F16 | LirType::BF16 => (2, 2),
        LirType::F32 => (4, 4),
        LirType::F64 | LirType::Ptr { .. } => (8, 8),
        LirType::Vec { elem, len } => {
            let key = LayoutCacheKey::Vec(Arc::as_ptr(elem) as usize, *len);
            if let Some(&res) = cache.get(&key) {
                return res;
            }
            let (es, _) = lir_type_layout_cached(elem, cache);
            let n = u32::from(*len);
            let alloc_n = if n == 3 { 4 } else { n };
            let sz = es.saturating_mul(alloc_n);
            let align = sz.checked_next_power_of_two().unwrap_or(16).clamp(1, 16);
            let res = (sz, align);
            cache.insert(key, res);
            res
        }
        LirType::Array { elem, len } => {
            let key = LayoutCacheKey::Array(Arc::as_ptr(elem) as usize, *len);
            if let Some(&res) = cache.get(&key) {
                return res;
            }
            let (es, ea) = lir_type_layout_cached(elem, cache);
            let res = (es.saturating_mul(*len), ea);
            cache.insert(key, res);
            res
        }
        LirType::Struct { fields, packed } => {
            let key = LayoutCacheKey::Struct(fields.as_ptr() as usize, fields.len(), *packed);
            if let Some(&res) = cache.get(&key) {
                return res;
            }
            let mut off = 0u32;
            let mut max_al = 1u32;
            for f in fields.iter() {
                let (fs, fa) = lir_type_layout_cached(f, cache);
                let eff_al = if *packed { 1 } else { fa };
                max_al = max_al.max(eff_al);
                if eff_al > 1 {
                    let rem = off % eff_al;
                    if rem != 0 {
                        off = off.saturating_add(eff_al - rem);
                    }
                }
                off = off.saturating_add(fs);
            }
            if max_al > 1 {
                let rem = off % max_al;
                if rem != 0 {
                    off = off.saturating_add(max_al - rem);
                }
            }
            let res = (off, max_al);
            cache.insert(key, res);
            res
        }
        LirType::Matrix8x8 { elem } => {
            let es = match elem {
                LirMatrixElem::F32 => 4,
                _ => 2,
            };
            (64 * es, 16)
        }
    }
}

/// Compute canonical `(byte_size, align)` of a [`LirType`] matching `AirModule::type_layout`.
pub fn lir_type_layout(ty: &LirType) -> (u32, u32) {
    match ty {
        LirType::Void | LirType::Opaque => (0, 1),
        LirType::Bool => (1, 1),
        LirType::Int { bits, .. } => {
            let bytes = u32::from(*bits).div_ceil(8).max(1);
            let align = bytes.checked_next_power_of_two().unwrap_or(8).min(8);
            let alloc_sz = if bytes <= 8 {
                bytes.checked_next_power_of_two().unwrap_or(8)
            } else {
                bytes
            };
            (alloc_sz, align)
        }
        LirType::F16 | LirType::BF16 => (2, 2),
        LirType::F32 => (4, 4),
        LirType::F64 | LirType::Ptr { .. } => (8, 8),
        LirType::Vec { elem, len }
            if !matches!(
                elem.as_ref(),
                LirType::Vec { .. } | LirType::Array { .. } | LirType::Struct { .. }
            ) =>
        {
            let (es, _) = lir_type_layout(elem);
            let n = u32::from(*len);
            let alloc_n = if n == 3 { 4 } else { n };
            let sz = es.saturating_mul(alloc_n);
            let align = sz.checked_next_power_of_two().unwrap_or(16).clamp(1, 16);
            (sz, align)
        }
        LirType::Matrix8x8 { elem } => {
            let es = match elem {
                LirMatrixElem::F32 => 4,
                _ => 2,
            };
            (64 * es, 16)
        }
        _ => {
            let mut cache = HashMap::new();
            lir_type_layout_cached(ty, &mut cache)
        }
    }
}

/// Backend-agnostic lowering options shared across pluggable shader emitters.
#[derive(Debug, Clone)]
pub struct AirLowerOptions {
    pub workgroup_size: [u32; 3],
    pub function_constants: BTreeMap<u32, FunctionConstantValue>,
    pub varying_locations: BTreeMap<String, u32>,
    pub emit_overrides_for_unspecified: bool,
    pub dynamic_threadgroup_bytes: u32,
    pub max_workgroup_memory: u32,
    pub bind_group: u32,
    pub fragment_bind_group: u32,
    pub pointer_model: PointerModel,
    pub has_int64: bool,
    pub has_float16: bool,
    pub has_storage_16bit: bool,
    pub has_storage_8bit: bool,
    pub has_subgroup_extended_types: bool,
    pub has_robust_buffer_access2: bool,
    pub has_storage_image_read_without_format: bool,
    pub has_clip_distance: bool,
    pub has_vertex_stores_and_atomics: bool,
    pub max_storage_buffer_range: u32,
    pub allow_non_wgsl_builtins: bool,
    pub allow_stencil_export: bool,
    pub matrix_tier: SubgroupMatrixTier,
    pub grid_size: Option<[u32; 3]>,
    pub local_size_spec_id_base: u32,
    pub max_immediate_bytes: u32,
}

impl Default for AirLowerOptions {
    fn default() -> Self {
        Self {
            workgroup_size: DEF_WG_SIZE,
            function_constants: BTreeMap::new(),
            varying_locations: BTreeMap::new(),
            emit_overrides_for_unspecified: false,
            dynamic_threadgroup_bytes: DEF_DYN_TG_BYTES,
            max_workgroup_memory: 0,
            bind_group: 0,
            fragment_bind_group: 1,
            pointer_model: PointerModel::Bindful,
            has_int64: false,
            has_float16: false,
            has_storage_16bit: false,
            has_storage_8bit: false,
            has_subgroup_extended_types: false,
            has_robust_buffer_access2: false,
            has_storage_image_read_without_format: true,
            has_clip_distance: true,
            has_vertex_stores_and_atomics: true,
            max_storage_buffer_range: air2_core::DEFAULT_MAX_STORAGE_BUFFER_RANGE,
            allow_non_wgsl_builtins: false,
            allow_stencil_export: false,
            matrix_tier: SubgroupMatrixTier::Auto,
            grid_size: None,
            local_size_spec_id_base: 0,
            max_immediate_bytes: 0,
        }
    }
}

impl AirLowerOptions {
    /// Resolve effective concrete [`SubgroupMatrixTier`] (`Auto` defaults to `Subgroups`).
    pub fn effective_matrix_tier(&self) -> SubgroupMatrixTier {
        match self.matrix_tier {
            SubgroupMatrixTier::Auto => SubgroupMatrixTier::Subgroups,
            concrete => concrete,
        }
    }

    /// Resolve effective total workgroup shared memory limit in bytes.
    /// `0` defaults to 32 KiB; non-zero values are capped at 64 KiB.
    pub fn effective_max_workgroup_memory(&self) -> u32 {
        if self.max_workgroup_memory == 0 {
            DEFAULT_MAX_WORKGROUP_BYTES
        } else {
            self.max_workgroup_memory.min(HARD_MAX_WORKGROUP_BYTES)
        }
    }

    /// Apply hardware capability flags from [`TargetCaps`].
    pub fn apply_target_caps(&mut self, caps: &TargetCaps) {
        self.has_int64 = caps.has_int64;
        self.has_float16 = caps.has_float16;
        self.has_storage_16bit = caps.has_storage_16bit;
        self.has_storage_8bit = caps.has_storage_8bit;
        self.has_subgroup_extended_types = caps.has_subgroup_extended_types;
        self.has_robust_buffer_access2 = caps.has_robust_buffer_access2;
        self.has_storage_image_read_without_format = caps.has_storage_image_read_without_format;
        self.has_clip_distance = caps.has_clip_distance;
        self.has_vertex_stores_and_atomics = caps.has_vertex_stores_and_atomics;
        self.max_storage_buffer_range = caps.effective_max_storage_buffer_range();
        self.allow_stencil_export = caps.has_stencil_export;
        self.max_immediate_bytes = caps.max_immediate_bytes.min(MAX_IMMEDIATE_BYTES);
        self.local_size_spec_id_base = caps.local_size_spec_id_base;
        if caps.max_workgroup_memory > 0 {
            self.max_workgroup_memory = caps.max_workgroup_memory;
            self.dynamic_threadgroup_bytes = self
                .dynamic_threadgroup_bytes
                .min(caps.max_workgroup_memory);
        }
    }

    /// Construct lowering options initialized from hardware [`TargetCaps`] and [`PointerModel`].
    pub fn from_caps(caps: &TargetCaps, pointer_model: PointerModel) -> Self {
        let mut opts = Self {
            pointer_model,
            ..Default::default()
        };
        opts.apply_target_caps(caps);
        opts
    }
}

/// Pluggable backend emitter consuming canonical [`LirModule`].
pub trait LirEmitter {
    type Output;

    /// Human-readable emitter identifier.
    fn name(&self) -> &str;

    /// Pointer lowering model required by this emitter.
    fn pointer_model(&self) -> PointerModel;

    /// Emit backend output from a validated canonical [`LirModule`].
    fn emit(&self, module: &LirModule, options: &AirLowerOptions)
        -> Result<Self::Output, AirError>;
}

/// IEEE-754 round-to-nearest-even conversion from `f32` to `f16` bit pattern.
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return if mant != 0 {
            sign | 0x7E00 | ((mant >> 13) as u16)
        } else {
            sign | 0x7C00
        };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let shift = (14 - new_exp) as u32;
        let m = mant | 0x0080_0000;
        let half = 1u32 << (shift - 1);
        let lsb = (m >> shift) & 1;
        let rounded = (m + (half - 1) + lsb) >> shift;
        return sign | (rounded as u16);
    }
    let round_bit = 0x1000u32;
    let lsb = (mant >> 13) & 1;
    let rounded = mant + (round_bit - 1) + lsb;
    if (rounded & 0x0080_0000) != 0 {
        let next_exp = new_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

/// IEEE-754 round-to-nearest-even conversion from `f32` to `bf16` bit pattern.
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Exact IEEE-754 round-to-nearest-even conversion from integer `(mag, neg)` to `f16` bits.
fn u64_to_f16_bits(mag: u64, neg: bool) -> u16 {
    let sign = if neg { 0x8000u16 } else { 0u16 };
    if mag == 0 {
        return sign;
    }
    let exp = 63 - mag.leading_zeros();
    if exp > 15 {
        return sign | 0x7C00;
    }
    if exp <= 10 {
        let mant = ((mag << (10 - exp)) & 0x3FF) as u16;
        return sign | (((15 + exp) as u16) << 10) | mant;
    }
    let shift = exp - 10;
    let kept = mag >> shift;
    let rem = mag & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    let round_up = rem > half || (rem == half && (kept & 1) != 0);
    let sig = kept + u64::from(round_up);
    if sig == 0x800 {
        if exp + 1 > 15 {
            sign | 0x7C00
        } else {
            sign | (((15 + exp + 1) as u16) << 10)
        }
    } else {
        sign | (((15 + exp) as u16) << 10) | ((sig & 0x3FF) as u16)
    }
}

/// Exact IEEE-754 round-to-nearest-even conversion from integer `(mag, neg)` to `bf16` bits.
fn u64_to_bf16_bits(mag: u64, neg: bool) -> u16 {
    let sign = if neg { 0x8000u16 } else { 0u16 };
    if mag == 0 {
        return sign;
    }
    let exp = 63 - mag.leading_zeros();
    if exp <= 7 {
        let mant = ((mag << (7 - exp)) & 0x7F) as u16;
        return sign | (((127 + exp) as u16) << 7) | mant;
    }
    let shift = exp - 7;
    let kept = mag >> shift;
    let rem = mag & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    let round_up = rem > half || (rem == half && (kept & 1) != 0);
    let sig = kept + u64::from(round_up);
    if sig == 0x100 {
        sign | (((127 + exp + 1) as u16) << 7)
    } else {
        sign | (((127 + exp) as u16) << 7) | ((sig & 0x7F) as u16)
    }
}

/// Convert a specialized [`FunctionConstantValue`] into a typed [`LirConst`] matching `ty`.
pub fn func_const_to_lir_const(bound: &FunctionConstantValue, ty: &LirType) -> LirConst {
    match (bound, ty) {
        (FunctionConstantValue::Bool(v), LirType::Int { bits, .. }) => LirConst::Int {
            bits: *bits,
            value: u64::from(*v),
        },
        (FunctionConstantValue::Bool(v), LirType::F16) => {
            LirConst::F16(u64_to_f16_bits(u64::from(*v), false))
        }
        (FunctionConstantValue::Bool(v), LirType::BF16) => {
            LirConst::BF16(u64_to_bf16_bits(u64::from(*v), false))
        }
        (FunctionConstantValue::Bool(v), LirType::F32) => LirConst::F32(if *v { 1.0 } else { 0.0 }),
        (FunctionConstantValue::Bool(v), LirType::F64) => LirConst::F64(if *v { 1.0 } else { 0.0 }),
        (FunctionConstantValue::Bool(v), _) => LirConst::Bool(*v),

        (FunctionConstantValue::F32(v), LirType::F16) => LirConst::F16(f32_to_f16_bits(*v)),
        (FunctionConstantValue::F32(v), LirType::BF16) => LirConst::BF16(f32_to_bf16_bits(*v)),
        (FunctionConstantValue::F32(v), LirType::F64) => LirConst::F64(f64::from(*v)),
        (FunctionConstantValue::F32(v), LirType::Bool) => LirConst::Bool(*v != 0.0),
        (FunctionConstantValue::F32(v), LirType::Int { bits, signed }) => LirConst::Int {
            bits: *bits,
            value: if *signed {
                (*v as i64) as u64
            } else {
                *v as u64
            },
        },
        (FunctionConstantValue::F32(v), _) => LirConst::F32(*v),

        (FunctionConstantValue::I32(v), LirType::Bool) => LirConst::Bool(*v != 0),
        (FunctionConstantValue::I32(v), LirType::F16) => {
            LirConst::F16(u64_to_f16_bits(u64::from(v.unsigned_abs()), *v < 0))
        }
        (FunctionConstantValue::I32(v), LirType::BF16) => {
            LirConst::BF16(u64_to_bf16_bits(u64::from(v.unsigned_abs()), *v < 0))
        }
        (FunctionConstantValue::I32(v), LirType::F32) => LirConst::F32(*v as f32),
        (FunctionConstantValue::I32(v), LirType::F64) => LirConst::F64(f64::from(*v)),
        (FunctionConstantValue::I32(v), LirType::Int { bits, .. }) => LirConst::Int {
            bits: *bits,
            value: *v as i64 as u64,
        },
        (FunctionConstantValue::I32(v), _) => LirConst::Int {
            bits: 32,
            value: *v as u32 as u64,
        },

        (FunctionConstantValue::U32(v), LirType::Bool) => LirConst::Bool(*v != 0),
        (FunctionConstantValue::U32(v), LirType::F16) => {
            LirConst::F16(u64_to_f16_bits(u64::from(*v), false))
        }
        (FunctionConstantValue::U32(v), LirType::BF16) => {
            LirConst::BF16(u64_to_bf16_bits(u64::from(*v), false))
        }
        (FunctionConstantValue::U32(v), LirType::F32) => LirConst::F32(*v as f32),
        (FunctionConstantValue::U32(v), LirType::F64) => LirConst::F64(f64::from(*v)),
        (FunctionConstantValue::U32(v), LirType::Int { bits, .. }) => LirConst::Int {
            bits: *bits,
            value: u64::from(*v),
        },
        (FunctionConstantValue::U32(v), _) => LirConst::Int {
            bits: 32,
            value: u64::from(*v),
        },

        (FunctionConstantValue::I64(v), LirType::Bool) => LirConst::Bool(*v != 0),
        (FunctionConstantValue::I64(v), LirType::F16) => {
            LirConst::F16(u64_to_f16_bits(v.unsigned_abs(), *v < 0))
        }
        (FunctionConstantValue::I64(v), LirType::BF16) => {
            LirConst::BF16(u64_to_bf16_bits(v.unsigned_abs(), *v < 0))
        }
        (FunctionConstantValue::I64(v), LirType::F32) => LirConst::F32(*v as f32),
        (FunctionConstantValue::I64(v), LirType::F64) => LirConst::F64(*v as f64),
        (FunctionConstantValue::I64(v), LirType::Int { bits, .. }) => LirConst::Int {
            bits: *bits,
            value: *v as u64,
        },
        (FunctionConstantValue::I64(v), _) => LirConst::Int {
            bits: 64,
            value: *v as u64,
        },

        (FunctionConstantValue::U64(v), LirType::Bool) => LirConst::Bool(*v != 0),
        (FunctionConstantValue::U64(v), LirType::F16) => {
            LirConst::F16(u64_to_f16_bits(*v, false))
        }
        (FunctionConstantValue::U64(v), LirType::BF16) => {
            LirConst::BF16(u64_to_bf16_bits(*v, false))
        }
        (FunctionConstantValue::U64(v), LirType::F32) => LirConst::F32(*v as f32),
        (FunctionConstantValue::U64(v), LirType::F64) => LirConst::F64(*v as f64),
        (FunctionConstantValue::U64(v), LirType::Int { bits, .. }) => LirConst::Int {
            bits: *bits,
            value: *v,
        },
        (FunctionConstantValue::U64(v), _) => LirConst::Int { bits: 64, value: *v },
    }
}
