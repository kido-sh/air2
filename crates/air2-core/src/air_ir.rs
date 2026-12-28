// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Typed in-memory representation of decoded Apple AIR LLVM bitcode.

use std::collections::BTreeMap;

use crate::error::AirError;

pub type TypeId = usize;
pub type ValueId = usize;
pub type BlockId = usize;
pub type MdId = usize;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AirType {
    Void,
    Int(u32),
    Half,
    Float,
    Double,
    BFloat,
    Pointer {
        pointee: Option<TypeId>,
        addr_space: u32,
    },
    Vector {
        elem: TypeId,
        len: u32,
    },
    Array {
        elem: TypeId,
        len: u64,
    },
    Struct {
        name: Option<String>,
        packed: bool,
        fields: Vec<TypeId>,
    },
    Function {
        ret: TypeId,
        params: Vec<TypeId>,
        vararg: bool,
    },
    Label,
    Metadata,
    Opaque,
}

#[derive(Debug, Clone, PartialEq)]
pub enum AirConst {
    Null,
    Undef,
    Poison,
    Int(u64),
    Float16(u16),
    BFloat16(u16),
    Float32(f32),
    Float64(f64),
    Aggregate(Vec<ValueId>),
    Data(Vec<u64>),
    ConstGep {
        source_elem_ty: Option<TypeId>,
        base: ValueId,
        indices: Vec<ValueId>,
    },
    ConstCast {
        op: CastOp,
        val: ValueId,
    },
    ConstBinOp {
        op: BinOp,
        lhs: ValueId,
        rhs: ValueId,
    },
}

impl AirConst {
    /// Visit every SSA `ValueId` operand referenced by this constant expression.
    pub fn for_each_operand(&self, mut f: impl FnMut(ValueId)) {
        match self {
            Self::Aggregate(elems) => {
                for &v in elems {
                    f(v);
                }
            }
            Self::ConstGep { base, indices, .. } => {
                f(*base);
                for &idx in indices {
                    f(idx);
                }
            }
            Self::ConstCast { val, .. } => f(*val),
            Self::ConstBinOp { lhs, rhs, .. } => {
                f(*lhs);
                f(*rhs);
            }
            Self::Null
            | Self::Undef
            | Self::Poison
            | Self::Int(_)
            | Self::Float16(_)
            | Self::BFloat16(_)
            | Self::Float32(_)
            | Self::Float64(_)
            | Self::Data(_) => {}
        }
    }

    /// Remap all `TypeId` and `ValueId` references inside this constant in place.
    pub fn remap_ids_in_place(
        &mut self,
        mut map_ty: impl FnMut(TypeId) -> TypeId,
        mut map_val: impl FnMut(ValueId) -> ValueId,
    ) {
        match self {
            Self::Aggregate(elems) => {
                for v in elems {
                    *v = map_val(*v);
                }
            }
            Self::ConstGep {
                source_elem_ty,
                base,
                indices,
            } => {
                if let Some(sty) = source_elem_ty {
                    *sty = map_ty(*sty);
                }
                *base = map_val(*base);
                for idx in indices {
                    *idx = map_val(*idx);
                }
            }
            Self::ConstCast { val, .. } => {
                *val = map_val(*val);
            }
            Self::ConstBinOp { lhs, rhs, .. } => {
                *lhs = map_val(*lhs);
                *rhs = map_val(*rhs);
            }
            Self::Null
            | Self::Undef
            | Self::Poison
            | Self::Int(_)
            | Self::Float16(_)
            | Self::BFloat16(_)
            | Self::Float32(_)
            | Self::Float64(_)
            | Self::Data(_) => {}
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    FNeg,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CastOp {
    Trunc,
    ZExt,
    SExt,
    FpToUi,
    FpToSi,
    UiToFp,
    SiToFp,
    FpTrunc,
    FpExt,
    PtrToInt,
    IntToPtr,
    BitCast,
    AddrSpaceCast,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpPred {
    // FCmp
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
    // ICmp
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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomicRmwOp {
    Xchg,
    Add,
    Sub,
    And,
    Or,
    Xor,
    Max,
    Min,
    UMax,
    UMin,
}

#[derive(Debug, Clone)]
pub enum AirInst {
    BinOp {
        result: ValueId,
        ty: TypeId,
        op: BinOp,
        lhs: ValueId,
        rhs: ValueId,
    },
    UnOp {
        result: ValueId,
        ty: TypeId,
        op: UnOp,
        operand: ValueId,
    },
    Cast {
        result: ValueId,
        ty: TypeId,
        op: CastOp,
        operand: ValueId,
    },
    Cmp {
        result: ValueId,
        ty: TypeId,
        pred: CmpPred,
        lhs: ValueId,
        rhs: ValueId,
    },
    Select {
        result: ValueId,
        ty: TypeId,
        cond: ValueId,
        true_val: ValueId,
        false_val: ValueId,
    },
    Load {
        result: ValueId,
        ty: TypeId,
        ptr: ValueId,
        align: u32,
    },
    AtomicLoad {
        result: ValueId,
        ty: TypeId,
        ptr: ValueId,
        align: u32,
        ordering: u8,
    },
    Store {
        ptr: ValueId,
        val: ValueId,
        align: u32,
    },
    AtomicStore {
        ptr: ValueId,
        val: ValueId,
        align: u32,
        ordering: u8,
    },
    Gep {
        result: ValueId,
        ty: TypeId,
        source_elem_ty: Option<TypeId>,
        base: ValueId,
        indices: Vec<ValueId>,
    },
    Alloca {
        result: ValueId,
        ty: TypeId,
        alloc_ty: TypeId,
        count: ValueId,
    },
    Phi {
        result: ValueId,
        ty: TypeId,
        incoming: Vec<(ValueId, BlockId)>,
    },
    Call {
        result: Option<ValueId>,
        ty: TypeId,
        callee: ValueId,
        args: Vec<ValueId>,
    },
    ExtractElement {
        result: ValueId,
        ty: TypeId,
        vec: ValueId,
        index: ValueId,
    },
    InsertElement {
        result: ValueId,
        ty: TypeId,
        vec: ValueId,
        elem: ValueId,
        index: ValueId,
    },
    ShuffleVector {
        result: ValueId,
        ty: TypeId,
        v1: ValueId,
        v2: ValueId,
        mask: ValueId,
    },
    ExtractValue {
        result: ValueId,
        ty: TypeId,
        agg: ValueId,
        indices: Vec<u32>,
    },
    InsertValue {
        result: ValueId,
        ty: TypeId,
        agg: ValueId,
        elem: ValueId,
        indices: Vec<u32>,
    },
    Freeze {
        result: ValueId,
        ty: TypeId,
        val: ValueId,
    },
    AtomicRmw {
        result: ValueId,
        ty: TypeId,
        op: AtomicRmwOp,
        ptr: ValueId,
        val: ValueId,
    },
    Fence,
    Ret {
        val: Option<ValueId>,
    },
    Br {
        dest: BlockId,
    },
    CondBr {
        cond: ValueId,
        true_dest: BlockId,
        false_dest: BlockId,
    },
    Switch {
        cond: ValueId,
        default_dest: BlockId,
        cases: Vec<(u64, BlockId)>,
    },
    Unreachable,
}

impl AirInst {
    pub fn is_terminator(&self) -> bool {
        matches!(
            self,
            Self::Ret { .. }
                | Self::Br { .. }
                | Self::CondBr { .. }
                | Self::Switch { .. }
                | Self::Unreachable
        )
    }

    pub fn result_id(&self) -> Option<ValueId> {
        match self {
            Self::BinOp { result, .. }
            | Self::UnOp { result, .. }
            | Self::Cast { result, .. }
            | Self::Cmp { result, .. }
            | Self::Select { result, .. }
            | Self::Load { result, .. }
            | Self::AtomicLoad { result, .. }
            | Self::Gep { result, .. }
            | Self::Alloca { result, .. }
            | Self::Phi { result, .. }
            | Self::ExtractElement { result, .. }
            | Self::InsertElement { result, .. }
            | Self::ShuffleVector { result, .. }
            | Self::ExtractValue { result, .. }
            | Self::InsertValue { result, .. }
            | Self::Freeze { result, .. }
            | Self::AtomicRmw { result, .. } => Some(*result),
            Self::Call { result, .. } => *result,
            _ => None,
        }
    }

    /// Visit every SSA `ValueId` operand read by this instruction.
    pub fn for_each_operand(&self, mut f: impl FnMut(ValueId)) {
        match self {
            Self::BinOp { lhs, rhs, .. } | Self::Cmp { lhs, rhs, .. } => {
                f(*lhs);
                f(*rhs);
            }
            Self::UnOp { operand, .. } | Self::Cast { operand, .. } => f(*operand),
            Self::Select {
                cond,
                true_val,
                false_val,
                ..
            } => {
                f(*cond);
                f(*true_val);
                f(*false_val);
            }
            Self::Load { ptr, .. } | Self::AtomicLoad { ptr, .. } => f(*ptr),
            Self::Store { ptr, val, .. }
            | Self::AtomicStore { ptr, val, .. }
            | Self::AtomicRmw { ptr, val, .. } => {
                f(*ptr);
                f(*val);
            }
            Self::Gep { base, indices, .. } => {
                f(*base);
                for &idx in indices {
                    f(idx);
                }
            }
            Self::Alloca { count, .. } => f(*count),
            Self::Phi { incoming, .. } => {
                for &(v, _) in incoming {
                    f(v);
                }
            }
            Self::Call { callee, args, .. } => {
                f(*callee);
                for &a in args {
                    f(a);
                }
            }
            Self::ExtractElement { vec, index, .. } => {
                f(*vec);
                f(*index);
            }
            Self::InsertElement {
                vec, elem, index, ..
            } => {
                f(*vec);
                f(*elem);
                f(*index);
            }
            Self::ShuffleVector { v1, v2, mask, .. } => {
                f(*v1);
                f(*v2);
                f(*mask);
            }
            Self::ExtractValue { agg, .. } => f(*agg),
            Self::InsertValue { agg, elem, .. } => {
                f(*agg);
                f(*elem);
            }
            Self::Freeze { val, .. } => f(*val),
            Self::Ret { val } => {
                if let Some(v) = val {
                    f(*v);
                }
            }
            Self::CondBr { cond, .. } | Self::Switch { cond, .. } => f(*cond),
            Self::Fence | Self::Br { .. } | Self::Unreachable => {}
        }
    }

    /// Remap all `TypeId`, `ValueId` (result and operands), and `BlockId` references in place.
    pub fn remap_ids_in_place(
        &mut self,
        mut map_ty: impl FnMut(TypeId) -> TypeId,
        mut map_val: impl FnMut(ValueId) -> ValueId,
        mut map_blk: impl FnMut(BlockId) -> BlockId,
    ) {
        match self {
            Self::BinOp {
                result,
                ty,
                lhs,
                rhs,
                ..
            } => {
                *result = map_val(*result);
                *ty = map_ty(*ty);
                *lhs = map_val(*lhs);
                *rhs = map_val(*rhs);
            }
            Self::UnOp {
                result,
                ty,
                operand,
                ..
            }
            | Self::Cast {
                result,
                ty,
                operand,
                ..
            } => {
                *result = map_val(*result);
                *ty = map_ty(*ty);
                *operand = map_val(*operand);
            }
            Self::Cmp {
                result,
                ty,
                lhs,
                rhs,
                ..
            } => {
                *result = map_val(*result);
                *ty = map_ty(*ty);
                *lhs = map_val(*lhs);
                *rhs = map_val(*rhs);
            }
            Self::Select {
                result,
                ty,
                cond,
                true_val,
                false_val,
            } => {
                *result = map_val(*result);
                *ty = map_ty(*ty);
                *cond = map_val(*cond);
                *true_val = map_val(*true_val);
                *false_val = map_val(*false_val);
            }
            Self::Load {
                result, ty, ptr, ..
            }
            | Self::AtomicLoad {
                result, ty, ptr, ..
            } => {
                *result = map_val(*result);
                *ty = map_ty(*ty);
                *ptr = map_val(*ptr);
            }
            Self::Store { ptr, val, .. } | Self::AtomicStore { ptr, val, .. } => {
                *ptr = map_val(*ptr);
                *val = map_val(*val);
            }
            Self::Gep {
                result,
                ty,
                source_elem_ty,
                base,
                indices,
            } => {
                *result = map_val(*result);
                *ty = map_ty(*ty);
                if let Some(sty) = source_elem_ty {
                    *sty = map_ty(*sty);
                }
                *base = map_val(*base);
                for idx in indices {
                    *idx = map_val(*idx);
                }
            }
            Self::Alloca {
                result,
                ty,
                alloc_ty,
                count,
            } => {
                *result = map_val(*result);
                *ty = map_ty(*ty);
                *alloc_ty = map_ty(*alloc_ty);
                *count = map_val(*count);
            }
            Self::Phi {
                result,
                ty,
                incoming,
            } => {
                *result = map_val(*result);
                *ty = map_ty(*ty);
                for (v, b) in incoming {
                    *v = map_val(*v);
                    *b = map_blk(*b);
                }
            }
            Self::Call {
                result,
                ty,
                callee,
                args,
            } => {
                if let Some(r) = result {
                    *r = map_val(*r);
                }
                *ty = map_ty(*ty);
                *callee = map_val(*callee);
                for a in args {
                    *a = map_val(*a);
                }
            }
            Self::ExtractElement {
                result,
                ty,
                vec,
                index,
            } => {
                *result = map_val(*result);
                *ty = map_ty(*ty);
                *vec = map_val(*vec);
                *index = map_val(*index);
            }
            Self::InsertElement {
                result,
                ty,
                vec,
                elem,
                index,
            } => {
                *result = map_val(*result);
                *ty = map_ty(*ty);
                *vec = map_val(*vec);
                *elem = map_val(*elem);
                *index = map_val(*index);
            }
            Self::ShuffleVector {
                result,
                ty,
                v1,
                v2,
                mask,
            } => {
                *result = map_val(*result);
                *ty = map_ty(*ty);
                *v1 = map_val(*v1);
                *v2 = map_val(*v2);
                *mask = map_val(*mask);
            }
            Self::ExtractValue {
                result, ty, agg, ..
            } => {
                *result = map_val(*result);
                *ty = map_ty(*ty);
                *agg = map_val(*agg);
            }
            Self::InsertValue {
                result,
                ty,
                agg,
                elem,
                ..
            } => {
                *result = map_val(*result);
                *ty = map_ty(*ty);
                *agg = map_val(*agg);
                *elem = map_val(*elem);
            }
            Self::Freeze { result, ty, val } => {
                *result = map_val(*result);
                *ty = map_ty(*ty);
                *val = map_val(*val);
            }
            Self::AtomicRmw {
                result,
                ty,
                ptr,
                val,
                ..
            } => {
                *result = map_val(*result);
                *ty = map_ty(*ty);
                *ptr = map_val(*ptr);
                *val = map_val(*val);
            }
            Self::Ret { val } => {
                if let Some(v) = val {
                    *v = map_val(*v);
                }
            }
            Self::Br { dest } => {
                *dest = map_blk(*dest);
            }
            Self::CondBr {
                cond,
                true_dest,
                false_dest,
            } => {
                *cond = map_val(*cond);
                *true_dest = map_blk(*true_dest);
                *false_dest = map_blk(*false_dest);
            }
            Self::Switch {
                cond,
                default_dest,
                cases,
            } => {
                *cond = map_val(*cond);
                *default_dest = map_blk(*default_dest);
                for (_, b) in cases {
                    *b = map_blk(*b);
                }
            }
            Self::Fence | Self::Unreachable => {}
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct AirBasicBlock {
    pub insts: Vec<AirInst>,
}

#[derive(Debug, Clone)]
pub enum AirValueKind {
    Global(usize),
    Function(usize),
    Const(AirConst),
    Arg(usize),
    Inst,
    ForwardRef,
}

#[derive(Debug, Clone)]
pub struct AirValue {
    pub ty: TypeId,
    pub kind: AirValueKind,
}

#[derive(Debug, Clone)]
pub struct AirGlobal {
    pub name: String,
    pub value_id: ValueId,
    pub value_ty: TypeId,
    pub ptr_ty: TypeId,
    pub addr_space: u32,
    pub is_const: bool,
    pub section: String,
    pub init_val: Option<ValueId>,
    pub strtab_range: Option<(usize, usize)>,
}

#[derive(Debug, Clone)]
pub struct AirFunction {
    pub name: String,
    pub value_id: ValueId,
    pub func_ty: TypeId,
    pub ret_ty: TypeId,
    pub param_tys: Vec<TypeId>,
    pub is_proto: bool,
    pub section: String,
    pub blocks: Vec<AirBasicBlock>,
    /// Function-local values (starts after module_value_count + args).
    pub local_values: Vec<AirValue>,
    pub arg_value_base: ValueId,
    pub strtab_range: Option<(usize, usize)>,
}

#[derive(Debug, Clone)]
pub enum AirMd {
    Null,
    String(String),
    Value { ty: TypeId, val: ValueId },
    Node(Vec<Option<MdId>>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AirBuiltin {
    GlobalInvocationId,
    LocalInvocationId,
    WorkgroupId,
    WorkgroupSize,
    NumWorkgroups,
    GridSize,
    LocalInvocationIndex,
    SubgroupLocalInvocationId,
    SubgroupSize,
    SubgroupId,
    NumSubgroups,
    QuadgroupLocalInvocationId,
    QuadgroupSize,
    QuadgroupId,
    NumQuadgroups,
    // Vertex & Fragment graphics builtins
    VertexId,
    InstanceId,
    BaseVertex,
    BaseInstance,
    Position,
    FrontFacing,
    SampleId,
    PointCoord,
    RenderTargetArrayIndex,
}

/// Concrete specialization value for a Metal `[[function_constant(N)]]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FunctionConstantValue {
    Bool(bool),
    U32(u32),
    I32(i32),
    F32(f32),
    U64(u64),
    I64(i64),
}

#[derive(Debug, Clone)]
pub struct KernelArgMeta {
    pub is_buffer: bool,
    pub slot: u32,
    pub addr_space: u32,
    pub is_readonly: bool,
    pub is_writable: bool,
    /// Optional declared buffer byte size from Apple AIR `"air.buffer_size"` metadata.
    pub buffer_size: Option<u32>,
    /// Optional declared pointee type byte size from Apple AIR `"air.arg_type_size"` metadata.
    pub arg_type_size: Option<u32>,
    /// Optional declared pointee type alignment from Apple AIR `"air.arg_type_align_size"` metadata.
    pub arg_type_align: Option<u32>,
    pub builtin: Option<AirBuiltin>,
    /// Optional global `ValueId` holding the implicit predicate for `[[function_constant(P)]]`
    /// conditional kernel buffer arguments.
    pub fc_predicate_global: Option<ValueId>,
    /// Optional predicate symbol name recorded in `!air.kernel` `air.function_constant` metadata.
    pub fc_predicate_name: Option<String>,
}

#[derive(Debug, Clone)]
pub struct FuncConstMeta {
    pub global_val_id: ValueId,
    pub spec_id: u32,
    pub value_ty: TypeId,
    pub is_air_bool: bool,
    pub name: String,
}

/// Decoded Apple AIR IR version from `!air.version` (for example `2.9.0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AirVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

/// Decoded Metal Shading Language version from `!air.language_version` (for example `4.0.0`, `4.1.0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MetalLanguageVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

#[derive(Debug, Clone)]
pub struct AirModule {
    pub types: Vec<AirType>,
    pub globals: Vec<AirGlobal>,
    pub functions: Vec<AirFunction>,
    pub module_values: Vec<AirValue>,
    pub metadata: Vec<AirMd>,
    pub named_metadata: BTreeMap<String, Vec<MdId>>,
    pub sections: Vec<String>,
    pub target_triple: String,
    pub data_layout: String,
}

impl AirModule {
    pub fn get_type(&self, id: TypeId) -> Result<&AirType, AirError> {
        self.types
            .get(id)
            .ok_or_else(|| AirError::Bitcode(format!("type id {id} out of range")))
    }

    /// Compute size and natural alignment of an AIR type (64-bit pointer data layout).
    /// Memoized per call to prevent exponential DAG blowup on deeply shared struct types.
    pub fn type_layout(&self, id: TypeId, depth: u32) -> Result<(u32, u32), AirError> {
        let mut cache = AirTypeLayoutCache::new(self);
        let mut steps = 0usize;
        cache.type_layout_budgeted(id, depth, &mut steps, usize::MAX)
    }

    pub fn struct_field_offsets(&self, struct_ty: TypeId) -> Result<Vec<(u32, TypeId)>, AirError> {
        let mut cache = AirTypeLayoutCache::new(self);
        let mut steps = 0usize;
        cache.struct_field_offsets_budgeted(struct_ty, &mut steps, usize::MAX)
    }

    pub fn struct_field_offset(&self, struct_ty: TypeId, field_idx: u32) -> Result<(u32, TypeId), AirError> {
        let AirType::Struct { packed, fields, .. } = self.get_type(struct_ty)? else {
            return Err(AirError::Lower("GEP field access on non-struct".to_string()));
        };
        if fields.len() > 256 {
            return Err(AirError::Lower("struct member count exceeds 256".to_string()));
        }
        let target = field_idx as usize;
        if target >= fields.len() {
            return Err(AirError::Lower("struct GEP field index out of bounds".to_string()));
        }
        let mut cache = AirTypeLayoutCache::new(self);
        let mut steps = 0usize;
        let mut offset = 0u32;
        for (i, &f) in fields.iter().enumerate() {
            let (fs, fa) = cache.type_layout_budgeted(f, 0, &mut steps, usize::MAX)?;
            let eff_align = if *packed { 1 } else { fa };
            offset = align_up_u32(offset, eff_align)?;
            if i == target {
                return Ok((offset, f));
            }
            offset = offset
                .checked_add(fs)
                .ok_or_else(|| AirError::Lower("struct offset overflow".to_string()))?;
        }
        Err(AirError::Lower("struct field not found".to_string()))
    }

    pub fn resolve_value<'a>(&'a self, func: &'a AirFunction, id: ValueId) -> Result<&'a AirValue, AirError> {
        if id < self.module_values.len() {
            Ok(&self.module_values[id])
        } else {
            let local_idx = id - self.module_values.len();
            func.local_values
                .get(local_idx)
                .ok_or_else(|| AirError::Bitcode(format!("value id {id} out of range")))
        }
    }

    pub fn md_str(&self, id: MdId) -> Option<&str> {
        match self.metadata.get(id)? {
            AirMd::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn md_u32(&self, id: MdId) -> Option<u32> {
        let AirMd::Value { val, .. } = self.metadata.get(id)? else {
            return None;
        };
        let v = self.module_values.get(*val)?;
        match v.kind {
            AirValueKind::Const(AirConst::Int(n)) => u32::try_from(n).ok(),
            AirValueKind::Const(AirConst::Null) => Some(0),
            _ => None,
        }
    }

    pub fn md_value_id(&self, id: MdId) -> Option<ValueId> {
        match self.metadata.get(id)? {
            AirMd::Value { val, .. } => Some(*val),
            _ => None,
        }
    }

    pub fn md_node(&self, id: MdId) -> Option<&[Option<MdId>]> {
        match self.metadata.get(id)? {
            AirMd::Node(ops) => Some(ops.as_slice()),
            _ => None,
        }
    }

    /// Parse the Apple AIR IR version tuple from `!air.version = !{!{i32 major, i32 minor, i32 patch}}`.
    pub fn air_version(&self) -> Option<AirVersion> {
        let nodes = self.named_metadata.get("air.version")?;
        for &nid in nodes {
            let ops = self.md_node(nid)?;
            if ops.len() < 2 {
                continue;
            }
            let major = ops[0].and_then(|id| self.md_u32(id))?;
            let minor = ops[1].and_then(|id| self.md_u32(id))?;
            let patch = ops.get(2).and_then(|o| *o).and_then(|id| self.md_u32(id)).unwrap_or(0);
            return Some(AirVersion { major, minor, patch });
        }
        None
    }

    /// Parse the Metal language version from `!air.language_version = !{!{!"Metal", i32 major, i32 minor, i32 patch}}`.
    pub fn language_version(&self) -> Option<MetalLanguageVersion> {
        let nodes = self.named_metadata.get("air.language_version")?;
        for &nid in nodes {
            let ops = self.md_node(nid)?;
            if ops.len() < 3 {
                continue;
            }
            if ops[0].and_then(|id| self.md_str(id)) != Some("Metal") {
                continue;
            }
            let major = ops[1].and_then(|id| self.md_u32(id))?;
            let minor = ops[2].and_then(|id| self.md_u32(id))?;
            let patch = ops.get(3).and_then(|o| *o).and_then(|id| self.md_u32(id)).unwrap_or(0);
            return Some(MetalLanguageVersion { major, minor, patch });
        }
        None
    }

    /// Find the kernel function index and its parsed argument metadata from `!air.kernel`.
    pub fn find_kernel(&self, name: &str) -> Result<(usize, Vec<KernelArgMeta>), AirError> {
        let kernel_mds = self
            .named_metadata
            .get("air.kernel")
            .ok_or_else(|| AirError::Lower("module missing !air.kernel metadata".to_string()))?;

        for &kmd_id in kernel_mds {
            let Some(ops) = self.md_node(kmd_id) else {
                continue;
            };
            let Some(fn_md_id) = ops.first().and_then(|o| *o) else {
                continue;
            };
            let Some(fn_val_id) = self.md_value_id(fn_md_id) else {
                continue;
            };
            let Some(AirValue {
                kind: AirValueKind::Function(fn_idx),
                ..
            }) = self.module_values.get(fn_val_id)
            else {
                continue;
            };
            let func = &self.functions[*fn_idx];
            if func.name != name {
                continue;
            }
            let arg_meta = self.parse_kernel_args(func, ops)?;
            return Ok((*fn_idx, arg_meta));
        }
        Err(AirError::Lower(format!(
            "compute kernel '{name}' not found in !air.kernel metadata"
        )))
    }

    fn parse_kernel_args(
        &self,
        func: &AirFunction,
        kernel_ops: &[Option<MdId>],
    ) -> Result<Vec<KernelArgMeta>, AirError> {
        let n_args = func.param_tys.len();
        let mut arg_meta = vec![
            KernelArgMeta {
                is_buffer: false,
                slot: 0,
                addr_space: 0,
                is_readonly: false,
                is_writable: false,
                buffer_size: None,
                arg_type_size: None,
                arg_type_align: None,
                builtin: None,
                fc_predicate_global: None,
                fc_predicate_name: None,
            };
            n_args
        ];
        let mut seen = vec![false; n_args];

        let Some(inputs_md_id) = kernel_ops.get(2).and_then(|o| *o) else {
            return Ok(arg_meta);
        };
        let Some(inputs) = self.md_node(inputs_md_id) else {
            return Ok(arg_meta);
        };
        for item in inputs.iter().flatten() {
            let Some(entry) = self.md_node(*item) else {
                continue;
            };
            if entry.len() < 2 {
                continue;
            }
            let Some(aidx_md) = entry[0] else {
                continue;
            };
            let Some(aidx) = self.md_u32(aidx_md) else {
                continue;
            };
            let aidx_u = aidx as usize;
            if aidx_u >= n_args {
                return Err(AirError::Lower("air.kernel arg index out of bounds".to_string()));
            }
            if seen[aidx_u] {
                return Err(AirError::Lower("duplicate air.kernel arg metadata".to_string()));
            }
            seen[aidx_u] = true;
            let am = &mut arg_meta[aidx_u];

            // Optional leading `!"air.function_constant", !pred_md` predicate on conditional args.
            let mut tag_idx = 1usize;
            if let Some("air.function_constant") = entry[tag_idx].and_then(|id| self.md_str(id)) {
                if let Some(pred_md) = entry.get(tag_idx + 1).and_then(|o| *o) {
                    if let Some(pred_ops) = self.md_node(pred_md) {
                        if let Some(gv_val_id) =
                            pred_ops.first().and_then(|o| *o).and_then(|id| self.md_value_id(id))
                        {
                            am.fc_predicate_global = Some(gv_val_id);
                        }
                        if let Some(pname) =
                            pred_ops.get(2).and_then(|o| *o).and_then(|id| self.md_str(id))
                        {
                            am.fc_predicate_name = Some(pname.to_string());
                        }
                    }
                }
                tag_idx += 2;
            }
            if tag_idx >= entry.len() {
                continue;
            }
            let Some(tag_md) = entry[tag_idx] else {
                continue;
            };
            let Some(tag) = self.md_str(tag_md) else {
                continue;
            };
            if tag == "air.buffer" {
                am.is_buffer = true;
                let mut has_explicit_addr_space = false;
                for j in (tag_idx + 1)..entry.len() {
                    let Some(k_md) = entry[j] else { continue };
                    let Some(key) = self.md_str(k_md) else {
                        continue;
                    };
                    if key == "air.location_index" {
                        if let Some(v_md) = entry.get(j + 1).and_then(|o| *o) {
                            am.slot = self.md_u32(v_md).ok_or_else(|| {
                                AirError::Lower("invalid air.location_index".to_string())
                            })?;
                        }
                    } else if key == "air.address_space" {
                        if let Some(v_md) = entry.get(j + 1).and_then(|o| *o) {
                            am.addr_space = self.md_u32(v_md).ok_or_else(|| {
                                AirError::Lower("invalid air.address_space".to_string())
                            })?;
                            has_explicit_addr_space = true;
                        }
                    } else if key == "air.read" {
                        am.is_readonly = true;
                    } else if key == "air.read_write" || key == "air.write" {
                        am.is_writable = true;
                    } else if key == "air.buffer_size" {
                        if let Some(v_md) = entry.get(j + 1).and_then(|o| *o) {
                            if let Some(sz) = self.md_u32(v_md) {
                                am.buffer_size = Some(sz);
                            }
                        }
                    } else if key == "air.arg_type_size" {
                        if let Some(v_md) = entry.get(j + 1).and_then(|o| *o) {
                            if let Some(sz) = self.md_u32(v_md) {
                                if sz > 0 {
                                    am.arg_type_size = Some(sz);
                                }
                            }
                        }
                    } else if key == "air.arg_type_align_size" {
                        if let Some(v_md) = entry.get(j + 1).and_then(|o| *o) {
                            if let Some(al) = self.md_u32(v_md) {
                                if al > 0 {
                                    am.arg_type_align = Some(al);
                                }
                            }
                        }
                    }
                }
                if !has_explicit_addr_space {
                    if let Ok(AirType::Pointer { addr_space, .. }) =
                        self.get_type(func.param_tys[aidx_u])
                    {
                        am.addr_space = *addr_space;
                    }
                }
            } else {
                let builtin = parse_builtin_tag(tag).ok_or_else(|| {
                    AirError::Lower(format!("unsupported air.kernel argument metadata: {tag}"))
                })?;
                am.builtin = Some(builtin);
            }
        }
        Ok(arg_meta)
    }

    /// Parse `!air.function_constants` and map any `air.static_init` aliases.
    pub fn parse_function_constants(&self) -> Result<BTreeMap<ValueId, FuncConstMeta>, AirError> {
        let mut fc_map: BTreeMap<ValueId, FuncConstMeta> = BTreeMap::new();
        let Some(fc_mds) = self.named_metadata.get("air.function_constants") else {
            return Ok(fc_map);
        };
        let mut used_ids = std::collections::BTreeSet::new();
        for &node_id in fc_mds {
            let Some(ops) = self.md_node(node_id) else {
                continue;
            };
            if ops.len() < 3 {
                continue;
            }
            let Some(gv_val_id) = ops[0].and_then(|id| self.md_value_id(id)) else {
                continue;
            };
            let Some(AirValue {
                kind: AirValueKind::Global(gidx),
                ..
            }) = self.module_values.get(gv_val_id)
            else {
                continue;
            };
            let gv = &self.globals[*gidx];
            if fc_map.contains_key(&gv_val_id) {
                return Err(AirError::Lower(
                    "duplicate air.function_constants global".to_string(),
                ));
            }
            let mut spec_id: Option<u32> = None;
            let mut is_air_bool = false;
            let mut fc_name = gv.name.clone();

            // Key-value form: !{ptr @gv, !"air.location_index", i32 N}
            for j in 1..ops.len().saturating_sub(1) {
                if let Some("air.location_index") = ops[j].and_then(|id| self.md_str(id)) {
                    spec_id = ops[j + 1].and_then(|id| self.md_u32(id));
                }
            }
            // Apple Metal positional form: !{ptr @gv, !"type_str", !"name_str", i32 N, i1 req}
            if spec_id.is_none() && ops.len() >= 4 {
                if let (Some(ty_s), Some(nm_s), Some(id_n)) = (
                    ops[1].and_then(|id| self.md_str(id)),
                    ops[2].and_then(|id| self.md_str(id)),
                    ops[3].and_then(|id| self.md_u32(id)),
                ) {
                    spec_id = Some(id_n);
                    fc_name = nm_s.to_string();
                    if ty_s == "bool" {
                        is_air_bool = true;
                    }
                }
            }

            let sid = spec_id.ok_or_else(|| {
                AirError::Lower("invalid air.function_constants location_index".to_string())
            })?;
            if sid > crate::caps::MAX_FC_SPEC_ID {
                return Err(AirError::Lower(format!(
                    "function constant SpecId exceeds {}",
                    crate::caps::MAX_FC_SPEC_ID
                )));
            }
            if !used_ids.insert(sid) {
                return Err(AirError::Lower(
                    "duplicate function constant SpecId".to_string(),
                ));
            }
            let vty = gv.value_ty;
            let is_bool_i8 = is_air_bool && matches!(self.get_type(vty), Ok(AirType::Int(8)));
            fc_map.insert(
                gv_val_id,
                FuncConstMeta {
                    global_val_id: gv_val_id,
                    spec_id: sid,
                    value_ty: vty,
                    is_air_bool: is_bool_i8,
                    name: fc_name,
                },
            );
        }

        // Propagate through Apple's `air.static_init` / `_GLOBAL__sub_I_*` initializer stores,
        // including `air.normalize_function_constant_predicate.*` wrapper calls for conditional
        // kernel buffer predicates (`@__metal_implicit_fc_pred_*`).
        for sf in &self.functions {
            if sf.is_proto {
                continue;
            }
            if sf.section != "air.static_init" && !sf.name.starts_with("_GLOBAL__sub_I_") {
                continue;
            }
            let mut load_src: BTreeMap<ValueId, ValueId> = BTreeMap::new();
            for bb in &sf.blocks {
                for inst in &bb.insts {
                    match inst {
                        AirInst::Load { result, ptr, .. } => {
                            load_src.insert(*result, *ptr);
                        }
                        AirInst::Call {
                            result: Some(res),
                            callee,
                            args,
                            ..
                        } if !args.is_empty() => {
                            if let Some(AirValue {
                                kind: AirValueKind::Function(fidx),
                                ..
                            }) = self.module_values.get(*callee)
                            {
                                let cname = &self.functions[*fidx].name;
                                if cname.starts_with("air.normalize_function_constant_predicate") {
                                    if let Some(&src_gv) = load_src.get(&args[0]) {
                                        load_src.insert(*res, src_gv);
                                    }
                                }
                            }
                        }
                        AirInst::Store { ptr, val, .. } => {
                            if let Some(&src_gv) = load_src.get(val) {
                                if let Some(meta) = fc_map.get(&src_gv).cloned() {
                                    fc_map.entry(*ptr).or_insert(FuncConstMeta {
                                        global_val_id: *ptr,
                                        ..meta
                                    });
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        Ok(fc_map)
    }
}

/// Height-aware type layout cache bound to an immutable [`AirModule`] borrow.
///
/// Reuses computed `(byte_size, align, max_height)` facts across repeated layout
/// queries while debiting every visited edge against a caller-supplied step budget.
#[derive(Debug)]
pub struct AirTypeLayoutCache<'a> {
    air: &'a AirModule,
    entries: std::collections::HashMap<TypeId, (u32, u32, u32)>,
}

impl<'a> AirTypeLayoutCache<'a> {
    pub fn new(air: &'a AirModule) -> Self {
        Self {
            air,
            entries: std::collections::HashMap::new(),
        }
    }

    pub fn type_layout_budgeted(
        &mut self,
        id: TypeId,
        depth: u32,
        visited_steps: &mut usize,
        max_steps: usize,
    ) -> Result<(u32, u32), AirError> {
        let mut visiting = Vec::new();
        let (sz, align, _) =
            self.type_layout_inner(id, depth, &mut visiting, visited_steps, max_steps)?;
        Ok((sz, align))
    }

    pub fn struct_field_offsets_budgeted(
        &mut self,
        struct_ty: TypeId,
        visited_steps: &mut usize,
        max_steps: usize,
    ) -> Result<Vec<(u32, TypeId)>, AirError> {
        let AirType::Struct { packed, fields, .. } = self.air.get_type(struct_ty)? else {
            return Err(AirError::Lower("struct_field_offsets on non-struct".to_string()));
        };
        if fields.len() > 256 {
            return Err(AirError::Lower("struct member count exceeds 256".to_string()));
        }
        let mut out = Vec::with_capacity(fields.len());
        let mut offset = 0u32;
        for &f in fields {
            let (fs, fa) = self.type_layout_budgeted(f, 0, visited_steps, max_steps)?;
            let eff_align = if *packed { 1 } else { fa };
            offset = align_up_u32(offset, eff_align)?;
            out.push((offset, f));
            offset = offset
                .checked_add(fs)
                .ok_or_else(|| AirError::Lower("struct offset overflow".to_string()))?;
        }
        Ok(out)
    }

    fn type_layout_inner(
        &mut self,
        id: TypeId,
        depth: u32,
        visiting: &mut Vec<TypeId>,
        visited_steps: &mut usize,
        max_steps: usize,
    ) -> Result<(u32, u32, u32), AirError> {
        if depth > 24 {
            return Err(AirError::Lower("type nesting too deep".to_string()));
        }
        if *visited_steps >= max_steps {
            return Err(AirError::Lower("type layout traversal step budget exceeded".to_string()));
        }
        *visited_steps += 1;
        if let Some(&(sz, align, h)) = self.entries.get(&id) {
            if depth.saturating_add(h) > 24 {
                return Err(AirError::Lower("type nesting too deep".to_string()));
            }
            return Ok((sz, align, h));
        }
        if visiting.contains(&id) {
            return Err(AirError::Lower("cyclic AIR type definition".to_string()));
        }
        visiting.push(id);
        let res = (|| -> Result<(u32, u32, u32), AirError> {
            match self.air.get_type(id)? {
                AirType::Void
                | AirType::Label
                | AirType::Metadata
                | AirType::Opaque
                | AirType::Function { .. } => Ok((0, 1, 0)),
                AirType::Int(bits) => {
                    let bytes = (*bits).div_ceil(8).max(1);
                    let align = bytes.checked_next_power_of_two().unwrap_or(8).min(8);
                    let alloc_sz = if bytes <= 8 {
                        bytes.checked_next_power_of_two().unwrap_or(8)
                    } else {
                        bytes
                    };
                    Ok((alloc_sz, align, 0))
                }
                AirType::Half | AirType::BFloat => Ok((2, 2, 0)),
                AirType::Float => Ok((4, 4, 0)),
                AirType::Double | AirType::Pointer { .. } => Ok((8, 8, 0)),
                AirType::Vector { elem, len } => {
                    let (es, _, eh) =
                        self.type_layout_inner(*elem, depth + 1, visiting, visited_steps, max_steps)?;
                    let n = *len;
                    // Metal / LLVM AIR vec3 has 4-element alloc size & alignment
                    let alloc_n = if n == 3 { 4 } else { n };
                    let sz = es
                        .checked_mul(alloc_n)
                        .ok_or_else(|| AirError::Lower("vector size overflow".to_string()))?;
                    let align = sz
                        .checked_next_power_of_two()
                        .ok_or_else(|| AirError::Lower("vector alignment overflow".to_string()))?
                        .clamp(1, 16);
                    Ok((sz, align, eh.saturating_add(1)))
                }
                AirType::Array { elem, len } => {
                    let (es, ea, eh) =
                        self.type_layout_inner(*elem, depth + 1, visiting, visited_steps, max_steps)?;
                    let len32 = u32::try_from(*len)
                        .map_err(|_| AirError::Lower("array length exceeds u32".to_string()))?;
                    let sz = es
                        .checked_mul(len32)
                        .ok_or_else(|| AirError::Lower("array size overflow".to_string()))?;
                    Ok((sz, ea, eh.saturating_add(1)))
                }
                AirType::Struct { packed, fields, .. } => {
                    if fields.len() > 256 {
                        return Err(AirError::Lower("struct member count exceeds 256".to_string()));
                    }
                    let mut offset = 0u32;
                    let mut max_align = 1u32;
                    let mut max_h = 0u32;
                    for &f in fields {
                        let (fs, fa, fh) =
                            self.type_layout_inner(f, depth + 1, visiting, visited_steps, max_steps)?;
                        let eff_align = if *packed { 1 } else { fa };
                        max_align = max_align.max(eff_align);
                        max_h = max_h.max(fh.saturating_add(1));
                        offset = align_up_u32(offset, eff_align)?;
                        offset = offset
                            .checked_add(fs)
                            .ok_or_else(|| AirError::Lower("struct size overflow".to_string()))?;
                    }
                    let total = align_up_u32(offset, max_align)?;
                    Ok((total, max_align, max_h))
                }
            }
        })();
        visiting.pop();
        if let Ok(triple) = res {
            self.entries.insert(id, triple);
        }
        res
    }
}

fn align_up_u32(v: u32, align: u32) -> Result<u32, AirError> {
    if align <= 1 {
        return Ok(v);
    }
    let rem = v % align;
    if rem == 0 {
        Ok(v)
    } else {
        v.checked_add(align - rem)
            .ok_or_else(|| AirError::Lower("alignment overflow".to_string()))
    }
}

pub(crate) fn parse_builtin_tag(s: &str) -> Option<AirBuiltin> {
    match s {
        "air.thread_position_in_grid" => Some(AirBuiltin::GlobalInvocationId),
        "air.thread_position_in_threadgroup" => Some(AirBuiltin::LocalInvocationId),
        "air.threadgroup_position_in_grid" => Some(AirBuiltin::WorkgroupId),
        "air.threads_per_threadgroup" => Some(AirBuiltin::WorkgroupSize),
        "air.threadgroups_per_grid" => Some(AirBuiltin::NumWorkgroups),
        "air.threads_per_grid" => Some(AirBuiltin::GridSize),
        "air.thread_index_in_threadgroup" => Some(AirBuiltin::LocalInvocationIndex),
        "air.thread_index_in_simdgroup" => Some(AirBuiltin::SubgroupLocalInvocationId),
        "air.threads_per_simdgroup" => Some(AirBuiltin::SubgroupSize),
        "air.simdgroup_index_in_threadgroup" => Some(AirBuiltin::SubgroupId),
        "air.simdgroups_per_threadgroup" => Some(AirBuiltin::NumSubgroups),
        "air.thread_index_in_quadgroup" => Some(AirBuiltin::QuadgroupLocalInvocationId),
        "air.threads_per_quadgroup" => Some(AirBuiltin::QuadgroupSize),
        "air.quadgroup_index_in_threadgroup" => Some(AirBuiltin::QuadgroupId),
        "air.quadgroups_per_threadgroup" => Some(AirBuiltin::NumQuadgroups),
        "air.vertex_id" => Some(AirBuiltin::VertexId),
        "air.instance_id" => Some(AirBuiltin::InstanceId),
        "air.base_vertex" => Some(AirBuiltin::BaseVertex),
        "air.base_instance" => Some(AirBuiltin::BaseInstance),
        "air.position" => Some(AirBuiltin::Position),
        "air.front_facing" => Some(AirBuiltin::FrontFacing),
        "air.sample_id" => Some(AirBuiltin::SampleId),
        "air.point_coord" => Some(AirBuiltin::PointCoord),
        "air.render_target_array_index" => Some(AirBuiltin::RenderTargetArrayIndex),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn air_inst_and_const_visitors_and_remappers_preserve_all_ids() {
        let mut c = AirConst::ConstGep {
            source_elem_ty: Some(3),
            base: 10,
            indices: vec![11, 12],
        };
        let mut c_ops = Vec::new();
        c.for_each_operand(|v| c_ops.push(v));
        assert_eq!(c_ops, vec![10, 11, 12]);
        c.remap_ids_in_place(|t| t + 100, |v| v + 1000);
        assert_eq!(
            c,
            AirConst::ConstGep {
                source_elem_ty: Some(103),
                base: 1010,
                indices: vec![1011, 1012],
            }
        );

        let mut phi = AirInst::Phi {
            result: 5,
            ty: 2,
            incoming: vec![(1, 10), (2, 20)],
        };
        let mut phi_ops = Vec::new();
        phi.for_each_operand(|v| phi_ops.push(v));
        assert_eq!(phi_ops, vec![1, 2]);
        phi.remap_ids_in_place(|t| t + 10, |v| v + 100, |b| b + 1000);
        match phi {
            AirInst::Phi {
                result,
                ty,
                incoming,
            } => {
                assert_eq!((result, ty), (105, 12));
                assert_eq!(incoming, vec![(101, 1010), (102, 1020)]);
            }
            _ => panic!("expected Phi"),
        }

        let mut sw = AirInst::Switch {
            cond: 7,
            default_dest: 3,
            cases: vec![(42, 4), (99, 5)],
        };
        let mut sw_ops = Vec::new();
        sw.for_each_operand(|v| sw_ops.push(v));
        assert_eq!(sw_ops, vec![7]);
        sw.remap_ids_in_place(|t| t, |v| v + 50, |b| b + 500);
        match sw {
            AirInst::Switch {
                cond,
                default_dest,
                cases,
            } => {
                assert_eq!((cond, default_dest), (57, 503));
                assert_eq!(cases, vec![(42, 504), (99, 505)]);
            }
            _ => panic!("expected Switch"),
        }
    }
}
