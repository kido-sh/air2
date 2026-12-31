// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust SPIR-V 1.5 binary word builder adhering to Vulkan 1.3 logical layout rules.

use std::collections::{BTreeSet, HashMap};

pub type Id = u32;

pub const SPV_MAGIC: u32 = 0x0723_0203;
pub const SPV_VERSION_1_5: u32 = 0x0001_0500;
pub const SPV_GENERATOR_AIR2: u32 = 0x0041_4952;

// Capabilities
pub const CAP_SHADER: u32 = 1;
pub const CAP_FLOAT16: u32 = 9;
pub const CAP_FLOAT64: u32 = 10;
pub const CAP_INT64: u32 = 11;
pub const CAP_INT64_ATOMICS: u32 = 12;
pub const CAP_INT16: u32 = 22;
pub const CAP_IMAGE_GATHER_EXTENDED: u32 = 25;
pub const CAP_CLIP_DISTANCE: u32 = 32;
pub const CAP_IMAGE_CUBE_ARRAY: u32 = 34;
pub const CAP_SAMPLE_RATE_SHADING: u32 = 35;
pub const CAP_INT8: u32 = 39;
pub const CAP_INPUT_ATTACHMENT: u32 = 40;
pub const CAP_SAMPLED_1D: u32 = 43;
pub const CAP_IMAGE_1D: u32 = 44;
pub const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
pub const CAP_IMAGE_QUERY: u32 = 50;
pub const CAP_DERIVATIVE_CONTROL: u32 = 51;
pub const CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
pub const CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
pub const CAP_GROUP_NON_UNIFORM: u32 = 61;
pub const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
pub const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
pub const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
pub const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
pub const CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE: u32 = 66;
pub const CAP_GROUP_NON_UNIFORM_CLUSTERED: u32 = 67;
pub const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
pub const CAP_SHADER_LAYER: u32 = 69;
pub const CAP_DRAW_PARAMETERS: u32 = 4427;
pub const CAP_STORAGE_BUFFER_16BIT: u32 = 4433;
pub const CAP_STORAGE_BUFFER_8BIT: u32 = 4448;
pub const CAP_RAY_QUERY_KHR: u32 = 4472;
pub const CAP_STENCIL_EXPORT_EXT: u32 = 5013;
pub const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;

// Addressing / Memory models
pub const ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
pub const MEM_MODEL_GLSL450: u32 = 1;

// Execution models & modes
pub const EXEC_MODEL_VERTEX: u32 = 0;
pub const EXEC_MODEL_FRAGMENT: u32 = 4;
pub const EXEC_MODEL_GLCOMPUTE: u32 = 5;
pub const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
pub const EXEC_MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
pub const EXEC_MODE_DEPTH_REPLACING: u32 = 12;
pub const EXEC_MODE_LOCAL_SIZE_ID: u32 = 38;
pub const EXEC_MODE_STENCIL_REF_REPLACING_EXT: u32 = 5027;

// Storage classes
pub const SC_UNIFORM_CONSTANT: u32 = 0;
pub const SC_INPUT: u32 = 1;
pub const SC_OUTPUT: u32 = 3;
pub const SC_WORKGROUP: u32 = 4;
pub const SC_PRIVATE: u32 = 6;
pub const SC_FUNCTION: u32 = 7;
pub const SC_PUSH_CONSTANT: u32 = 9;
pub const SC_STORAGE_BUFFER: u32 = 12;
pub const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

// Decorations
pub const DEC_SPEC_ID: u32 = 1;
pub const DEC_BLOCK: u32 = 2;
pub const DEC_ARRAY_STRIDE: u32 = 6;
pub const DEC_BUILTIN: u32 = 11;
pub const DEC_NO_PERSPECTIVE: u32 = 13;
pub const DEC_FLAT: u32 = 14;
pub const DEC_CENTROID: u32 = 16;
pub const DEC_SAMPLE: u32 = 17;
pub const DEC_NON_WRITABLE: u32 = 24;
pub const DEC_NON_READABLE: u32 = 25;
pub const DEC_LOCATION: u32 = 30;
pub const DEC_INDEX: u32 = 32;
pub const DEC_BINDING: u32 = 33;
pub const DEC_DESCRIPTOR_SET: u32 = 34;
pub const DEC_OFFSET: u32 = 35;
pub const DEC_INPUT_ATTACHMENT_INDEX: u32 = 43;

// BuiltIns
pub const BI_POSITION: u32 = 0;
pub const BI_POINT_SIZE: u32 = 1;
pub const BI_CLIP_DISTANCE: u32 = 3;
pub const BI_LAYER: u32 = 9;
pub const BI_FRAG_COORD: u32 = 15;
pub const BI_POINT_COORD: u32 = 16;
pub const BI_FRONT_FACING: u32 = 17;
pub const BI_SAMPLE_ID: u32 = 18;
pub const BI_SAMPLE_MASK: u32 = 20;
pub const BI_FRAG_DEPTH: u32 = 22;
pub const BI_NUM_WORKGROUPS: u32 = 24;
pub const BI_WORKGROUP_SIZE: u32 = 25;
pub const BI_WORKGROUP_ID: u32 = 26;
pub const BI_LOCAL_INVOCATION_ID: u32 = 27;
pub const BI_GLOBAL_INVOCATION_ID: u32 = 28;
pub const BI_LOCAL_INVOCATION_INDEX: u32 = 29;
pub const BI_SUBGROUP_SIZE: u32 = 36;
pub const BI_NUM_SUBGROUPS: u32 = 38;
pub const BI_SUBGROUP_ID: u32 = 40;
pub const BI_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
pub const BI_VERTEX_INDEX: u32 = 42;
pub const BI_INSTANCE_INDEX: u32 = 43;
pub const BI_BASE_VERTEX: u32 = 4424;
pub const BI_BASE_INSTANCE: u32 = 4425;
pub const BI_FRAG_STENCIL_REF_EXT: u32 = 5014;

// Image dimensions, formats, and operands
pub const DIM_1D: u32 = 0;
pub const DIM_2D: u32 = 1;
pub const DIM_3D: u32 = 2;
pub const DIM_CUBE: u32 = 3;
pub const DIM_SUBPASS_DATA: u32 = 6;

pub const IMG_FMT_UNKNOWN: u32 = 0;
pub const IMG_FMT_RGBA32F: u32 = 1;
pub const IMG_FMT_RGBA16F: u32 = 2;
pub const IMG_FMT_RGBA32UI: u32 = 30;
pub const IMG_FMT_RGBA32I: u32 = 21;

pub const IMG_OP_BIAS: u32 = 0x01;
pub const IMG_OP_LOD: u32 = 0x02;
pub const IMG_OP_GRAD: u32 = 0x04;
pub const IMG_OP_CONST_OFFSET: u32 = 0x08;
pub const IMG_OP_SAMPLE: u32 = 0x40;

// Scopes
pub const SCOPE_DEVICE: u32 = 1;
pub const SCOPE_WORKGROUP: u32 = 2;
pub const SCOPE_SUBGROUP: u32 = 3;

// Memory semantics
pub const MEM_SEM_NONE: u32 = 0x0;
pub const MEM_SEM_ACQUIRE: u32 = 0x2;
pub const MEM_SEM_RELEASE: u32 = 0x4;
pub const MEM_SEM_ACQUIRE_RELEASE: u32 = 0x8;
pub const MEM_SEM_UNIFORM_MEM: u32 = 0x40;
pub const MEM_SEM_WORKGROUP_MEM: u32 = 0x100;
pub const MEM_SEM_IMAGE_MEM: u32 = 0x800;

// Memory access flags
pub const MEM_ACCESS_ALIGNED: u32 = 0x2;

// Group operations
pub const GROUP_OP_REDUCE: u32 = 0;
pub const GROUP_OP_INCLUSIVE_SCAN: u32 = 1;
pub const GROUP_OP_EXCLUSIVE_SCAN: u32 = 2;
pub const GROUP_OP_CLUSTERED_REDUCE: u32 = 3;

// SPIR-V Opcodes
pub const OP_NAME: u16 = 5;
pub const OP_MEMBER_NAME: u16 = 6;
pub const OP_EXTENSION: u16 = 10;
pub const OP_EXT_INST_IMPORT: u16 = 11;
pub const OP_EXT_INST: u16 = 12;
pub const OP_MEMORY_MODEL: u16 = 14;
pub const OP_ENTRY_POINT: u16 = 15;
pub const OP_EXECUTION_MODE: u16 = 16;
pub const OP_CAPABILITY: u16 = 17;
pub const OP_TYPE_VOID: u16 = 19;
pub const OP_TYPE_BOOL: u16 = 20;
pub const OP_TYPE_INT: u16 = 21;
pub const OP_TYPE_FLOAT: u16 = 22;
pub const OP_TYPE_VECTOR: u16 = 23;
pub const OP_TYPE_IMAGE: u16 = 25;
pub const OP_TYPE_SAMPLER: u16 = 26;
pub const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
pub const OP_TYPE_ARRAY: u16 = 28;
pub const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
pub const OP_TYPE_STRUCT: u16 = 30;
pub const OP_TYPE_POINTER: u16 = 32;
pub const OP_TYPE_FUNCTION: u16 = 33;
pub const OP_TYPE_RAY_QUERY_KHR: u16 = 4472;
pub const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
pub const OP_RAY_QUERY_TERMINATE_KHR: u16 = 4474;
pub const OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR: u16 = 4476;
pub const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
pub const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
pub const OP_RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;
pub const OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR: u16 = 6019;
pub const OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR: u16 = 6020;
pub const OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR: u16 = 6022;
pub const OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR: u16 = 6023;
pub const OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;
pub const OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR: u16 = 6025;
pub const OP_TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;
pub const OP_CONSTANT_TRUE: u16 = 41;
pub const OP_CONSTANT_FALSE: u16 = 42;
pub const OP_CONSTANT: u16 = 43;
pub const OP_CONSTANT_COMPOSITE: u16 = 44;
pub const OP_CONSTANT_NULL: u16 = 46;
pub const OP_SPEC_CONSTANT_TRUE: u16 = 48;
pub const OP_SPEC_CONSTANT_FALSE: u16 = 49;
pub const OP_SPEC_CONSTANT: u16 = 50;
pub const OP_SPEC_CONSTANT_COMPOSITE: u16 = 51;
pub const OP_FUNCTION: u16 = 54;
pub const OP_FUNCTION_PARAMETER: u16 = 55;
pub const OP_FUNCTION_END: u16 = 56;
pub const OP_FUNCTION_CALL: u16 = 57;
pub const OP_VARIABLE: u16 = 59;
pub const OP_LOAD: u16 = 61;
pub const OP_STORE: u16 = 62;
pub const OP_ACCESS_CHAIN: u16 = 65;
pub const OP_ARRAY_LENGTH: u16 = 68;
pub const OP_DECORATE: u16 = 71;
pub const OP_MEMBER_DECORATE: u16 = 72;
pub const OP_VECTOR_EXTRACT_DYNAMIC: u16 = 77;
pub const OP_VECTOR_INSERT_DYNAMIC: u16 = 78;
pub const OP_VECTOR_SHUFFLE: u16 = 79;
pub const OP_COMPOSITE_CONSTRUCT: u16 = 80;
pub const OP_COMPOSITE_EXTRACT: u16 = 81;
pub const OP_COMPOSITE_INSERT: u16 = 82;
pub const OP_SAMPLED_IMAGE: u16 = 86;
pub const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
pub const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
pub const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
pub const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
pub const OP_IMAGE_FETCH: u16 = 95;
pub const OP_IMAGE_GATHER: u16 = 96;
pub const OP_IMAGE_READ: u16 = 98;
pub const OP_IMAGE_WRITE: u16 = 99;
pub const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
pub const OP_IMAGE_QUERY_SIZE: u16 = 104;
pub const OP_IMAGE_QUERY_LEVELS: u16 = 106;
pub const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
pub const OP_CONVERT_F_TO_U: u16 = 109;
pub const OP_CONVERT_F_TO_S: u16 = 110;
pub const OP_CONVERT_S_TO_F: u16 = 111;
pub const OP_CONVERT_U_TO_F: u16 = 112;
pub const OP_U_CONVERT: u16 = 113;
pub const OP_S_CONVERT: u16 = 114;
pub const OP_F_CONVERT: u16 = 115;
pub const OP_BITCAST: u16 = 124;
pub const OP_CONVERT_U_TO_PTR: u16 = 120;
pub const OP_CONVERT_PTR_TO_U: u16 = 117;
pub const OP_S_NEGATE: u16 = 126;
pub const OP_F_NEGATE: u16 = 127;
pub const OP_I_ADD: u16 = 128;
pub const OP_F_ADD: u16 = 129;
pub const OP_I_SUB: u16 = 130;
pub const OP_F_SUB: u16 = 131;
pub const OP_I_MUL: u16 = 132;
pub const OP_F_MUL: u16 = 133;
pub const OP_U_DIV: u16 = 134;
pub const OP_S_DIV: u16 = 135;
pub const OP_F_DIV: u16 = 136;
pub const OP_U_MOD: u16 = 137;
pub const OP_S_REM: u16 = 138;
pub const OP_F_REM: u16 = 140;
pub const OP_DOT: u16 = 148;
pub const OP_U_MUL_EXTENDED: u16 = 151;
pub const OP_S_MUL_EXTENDED: u16 = 152;
pub const OP_ANY: u16 = 154;
pub const OP_ALL: u16 = 155;
pub const OP_IS_NAN: u16 = 156;
pub const OP_IS_INF: u16 = 157;
pub const OP_LOGICAL_EQUAL: u16 = 164;
pub const OP_LOGICAL_NOT_EQUAL: u16 = 165;
pub const OP_LOGICAL_OR: u16 = 166;
pub const OP_LOGICAL_AND: u16 = 167;
pub const OP_LOGICAL_NOT: u16 = 168;
pub const OP_SELECT: u16 = 169;
pub const OP_I_EQUAL: u16 = 170;
pub const OP_I_NOT_EQUAL: u16 = 171;
pub const OP_U_GREATER_THAN: u16 = 172;
pub const OP_S_GREATER_THAN: u16 = 173;
pub const OP_U_GREATER_THAN_EQUAL: u16 = 174;
pub const OP_S_GREATER_THAN_EQUAL: u16 = 175;
pub const OP_U_LESS_THAN: u16 = 176;
pub const OP_S_LESS_THAN: u16 = 177;
pub const OP_U_LESS_THAN_EQUAL: u16 = 178;
pub const OP_S_LESS_THAN_EQUAL: u16 = 179;
pub const OP_F_ORD_EQUAL: u16 = 180;
pub const OP_F_UNORD_EQUAL: u16 = 181;
pub const OP_F_ORD_NOT_EQUAL: u16 = 182;
pub const OP_F_UNORD_NOT_EQUAL: u16 = 183;
pub const OP_F_ORD_LESS_THAN: u16 = 184;
pub const OP_F_UNORD_LESS_THAN: u16 = 185;
pub const OP_F_ORD_GREATER_THAN: u16 = 186;
pub const OP_F_UNORD_GREATER_THAN: u16 = 187;
pub const OP_F_ORD_LESS_THAN_EQUAL: u16 = 188;
pub const OP_F_UNORD_LESS_THAN_EQUAL: u16 = 189;
pub const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;
pub const OP_F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
pub const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
pub const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
pub const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
pub const OP_BITWISE_OR: u16 = 197;
pub const OP_BITWISE_XOR: u16 = 198;
pub const OP_BITWISE_AND: u16 = 199;
pub const OP_NOT: u16 = 200;
pub const OP_BIT_REVERSE: u16 = 204;
pub const OP_BIT_COUNT: u16 = 205;
pub const OP_DPDX: u16 = 207;
pub const OP_DPDY: u16 = 208;
pub const OP_FWIDTH: u16 = 209;
pub const OP_DPDX_FINE: u16 = 210;
pub const OP_DPDY_FINE: u16 = 211;
pub const OP_FWIDTH_FINE: u16 = 212;
pub const OP_DPDX_COARSE: u16 = 213;
pub const OP_DPDY_COARSE: u16 = 214;
pub const OP_FWIDTH_COARSE: u16 = 215;
pub const OP_CONTROL_BARRIER: u16 = 224;
pub const OP_MEMORY_BARRIER: u16 = 225;
pub const OP_ATOMIC_LOAD: u16 = 227;
pub const OP_ATOMIC_STORE: u16 = 228;
pub const OP_ATOMIC_EXCHANGE: u16 = 229;
pub const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
pub const OP_ATOMIC_I_ADD: u16 = 234;
pub const OP_ATOMIC_I_SUB: u16 = 235;
pub const OP_ATOMIC_S_MIN: u16 = 236;
pub const OP_ATOMIC_U_MIN: u16 = 237;
pub const OP_ATOMIC_S_MAX: u16 = 238;
pub const OP_ATOMIC_U_MAX: u16 = 239;
pub const OP_ATOMIC_AND: u16 = 240;
pub const OP_ATOMIC_OR: u16 = 241;
pub const OP_ATOMIC_XOR: u16 = 242;
pub const OP_LOOP_MERGE: u16 = 246;
pub const OP_SELECTION_MERGE: u16 = 247;
pub const OP_LABEL: u16 = 248;
pub const OP_BRANCH: u16 = 249;
pub const OP_BRANCH_CONDITIONAL: u16 = 250;
pub const OP_SWITCH: u16 = 251;
pub const OP_KILL: u16 = 252;
pub const OP_RETURN: u16 = 253;
pub const OP_RETURN_VALUE: u16 = 254;
pub const OP_UNREACHABLE: u16 = 255;
pub const OP_EXECUTION_MODE_ID: u16 = 331;
pub const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
pub const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
pub const OP_GROUP_NON_UNIFORM_BROADCAST: u16 = 337;
pub const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
pub const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
pub const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
pub const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
pub const OP_GROUP_NON_UNIFORM_SHUFFLE_UP: u16 = 347;
pub const OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN: u16 = 348;
pub const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
pub const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
pub const OP_GROUP_NON_UNIFORM_I_MUL: u16 = 351;
pub const OP_GROUP_NON_UNIFORM_F_MUL: u16 = 352;
pub const OP_GROUP_NON_UNIFORM_S_MIN: u16 = 353;
pub const OP_GROUP_NON_UNIFORM_U_MIN: u16 = 354;
pub const OP_GROUP_NON_UNIFORM_F_MIN: u16 = 355;
pub const OP_GROUP_NON_UNIFORM_S_MAX: u16 = 356;
pub const OP_GROUP_NON_UNIFORM_U_MAX: u16 = 357;
pub const OP_GROUP_NON_UNIFORM_F_MAX: u16 = 358;
pub const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
pub const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
pub const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;
pub const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
pub const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;

// GLSL.std.450 instruction numbers
pub const GLSL_ROUND: u32 = 1;
pub const GLSL_ROUND_EVEN: u32 = 2;
pub const GLSL_TRUNC: u32 = 3;
pub const GLSL_FABS: u32 = 4;
pub const GLSL_SABS: u32 = 5;
pub const GLSL_FSIGN: u32 = 6;
pub const GLSL_SSIGN: u32 = 7;
pub const GLSL_FLOOR: u32 = 8;
pub const GLSL_CEIL: u32 = 9;
pub const GLSL_FRACT: u32 = 10;
pub const GLSL_SIN: u32 = 13;
pub const GLSL_COS: u32 = 14;
pub const GLSL_TAN: u32 = 15;
pub const GLSL_ASIN: u32 = 16;
pub const GLSL_ACOS: u32 = 17;
pub const GLSL_ATAN: u32 = 18;
pub const GLSL_SINH: u32 = 19;
pub const GLSL_COSH: u32 = 20;
pub const GLSL_TANH: u32 = 21;
pub const GLSL_ASINH: u32 = 22;
pub const GLSL_ACOSH: u32 = 23;
pub const GLSL_ATANH: u32 = 24;
pub const GLSL_ATAN2: u32 = 25;
pub const GLSL_POW: u32 = 26;
pub const GLSL_EXP: u32 = 27;
pub const GLSL_LOG: u32 = 28;
pub const GLSL_EXP2: u32 = 29;
pub const GLSL_LOG2: u32 = 30;
pub const GLSL_SQRT: u32 = 31;
pub const GLSL_INVERSE_SQRT: u32 = 32;
pub const GLSL_FMIN: u32 = 37;
pub const GLSL_UMIN: u32 = 38;
pub const GLSL_SMIN: u32 = 39;
pub const GLSL_FMAX: u32 = 40;
pub const GLSL_UMAX: u32 = 41;
pub const GLSL_SMAX: u32 = 42;
pub const GLSL_FCLAMP: u32 = 43;
pub const GLSL_UCLAMP: u32 = 44;
pub const GLSL_SCLAMP: u32 = 45;
pub const GLSL_FMIX: u32 = 46;
pub const GLSL_STEP: u32 = 48;
pub const GLSL_SMOOTHSTEP: u32 = 49;
pub const GLSL_FMA: u32 = 50;
pub const GLSL_LDEXP: u32 = 53;
pub const GLSL_PACK_SNORM_4X8: u32 = 54;
pub const GLSL_PACK_UNORM_4X8: u32 = 55;
pub const GLSL_PACK_SNORM_2X16: u32 = 56;
pub const GLSL_PACK_UNORM_2X16: u32 = 57;
pub const GLSL_PACK_HALF_2X16: u32 = 58;
pub const GLSL_UNPACK_SNORM_2X16: u32 = 60;
pub const GLSL_UNPACK_UNORM_2X16: u32 = 61;
pub const GLSL_UNPACK_HALF_2X16: u32 = 62;
pub const GLSL_UNPACK_SNORM_4X8: u32 = 63;
pub const GLSL_UNPACK_UNORM_4X8: u32 = 64;
pub const GLSL_LENGTH: u32 = 66;
pub const GLSL_DISTANCE: u32 = 67;
pub const GLSL_CROSS: u32 = 68;
pub const GLSL_NORMALIZE: u32 = 69;
pub const GLSL_REFLECT: u32 = 71;
pub const GLSL_REFRACT: u32 = 72;
pub const GLSL_FIND_ILSB: u32 = 73;
pub const GLSL_FIND_UMSB: u32 = 75;
pub const GLSL_NCLAMP: u32 = 81;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeKey {
    Void,
    Bool,
    Int(u32, u32),
    Float(u32),
    Vec(Id, u32),
    Image(Id, u32, u32, u32, u32, u32, u32),
    Sampler,
    SampledImage(Id),
    AccelStruct,
    RayQuery,
    Array(Id, Id),
    RuntimeArray(Id, u32),
    Struct(Vec<Id>, u32),
    Pointer(u32, Id),
    Func(Id, Vec<Id>),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ConstKey {
    Bool(bool),
    Scalar32(Id, u32),
    Scalar64(Id, u64),
    Null(Id),
    Composite(Id, Vec<Id>),
}

pub fn encode_string_words(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let total_bytes = bytes.len() + 1;
    let num_words = total_bytes.div_ceil(4);
    let mut words = vec![0u32; num_words];
    for (i, &b) in bytes.iter().enumerate() {
        words[i / 4] |= (b as u32) << ((i % 4) * 8);
    }
    words
}

pub fn push_inst(buf: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let word_count = 1 + operands.len();
    debug_assert!(word_count <= 0xFFFF);
    buf.push(((word_count as u32) << 16) | (opcode as u32));
    buf.extend_from_slice(operands);
}

/// Complete SPIR-V 1.5 module accumulator with section ordering and deduplicated pools.
pub struct SpvBuilder {
    next_id: Id,
    capabilities: BTreeSet<u32>,
    extensions: BTreeSet<String>,
    pub glsl_ext_id: Id,
    exec_model: u32,
    entry_point_name: String,
    entry_func_id: Id,
    interface_vars: BTreeSet<Id>,
    execution_modes: Vec<u32>,
    debug_names: Vec<u32>,
    decorations: Vec<u32>,
    types_consts_globals: Vec<u32>,
    functions: Vec<u32>,

    type_cache: HashMap<TypeKey, Id>,
    const_cache: HashMap<ConstKey, Id>,
    const_u32_rev: HashMap<Id, u32>,
    const_u64_rev: HashMap<Id, u64>,
    struct_tag: u32,
}

impl SpvBuilder {
    pub fn new(entry_point_name: &str) -> Self {
        let mut b = Self {
            next_id: 1,
            capabilities: BTreeSet::new(),
            extensions: BTreeSet::new(),
            glsl_ext_id: 0,
            exec_model: EXEC_MODEL_GLCOMPUTE,
            entry_point_name: entry_point_name.to_string(),
            entry_func_id: 0,
            interface_vars: BTreeSet::new(),
            execution_modes: Vec::new(),
            debug_names: Vec::new(),
            decorations: Vec::new(),
            types_consts_globals: Vec::new(),
            functions: Vec::new(),
            type_cache: HashMap::new(),
            const_cache: HashMap::new(),
            const_u32_rev: HashMap::new(),
            const_u64_rev: HashMap::new(),
            struct_tag: 1,
        };
        b.add_capability(CAP_SHADER);
        b.add_capability(CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES);
        b.add_capability(CAP_INT64);
        b.add_extension("SPV_KHR_physical_storage_buffer");
        b.glsl_ext_id = b.alloc_id();
        b
    }

    pub fn alloc_id(&mut self) -> Id {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn add_capability(&mut self, cap: u32) {
        self.capabilities.insert(cap);
    }

    pub fn add_extension(&mut self, ext: &str) {
        self.extensions.insert(ext.to_string());
    }

    pub fn set_exec_model(&mut self, exec_model: u32) {
        self.exec_model = exec_model;
    }

    pub fn set_entry_func(&mut self, func_id: Id) {
        self.entry_func_id = func_id;
    }

    pub fn add_interface_var(&mut self, var_id: Id) {
        self.interface_vars.insert(var_id);
    }

    pub fn add_exec_mode(&mut self, func_id: Id, mode: u32, args: &[u32]) {
        let mut ops = Vec::with_capacity(2 + args.len());
        ops.push(func_id);
        ops.push(mode);
        ops.extend_from_slice(args);
        push_inst(&mut self.execution_modes, OP_EXECUTION_MODE, &ops);
    }

    pub fn set_local_size_id(&mut self, func_id: Id, sx: Id, sy: Id, sz: Id) {
        push_inst(
            &mut self.execution_modes,
            OP_EXECUTION_MODE_ID,
            &[func_id, EXEC_MODE_LOCAL_SIZE_ID, sx, sy, sz],
        );
    }

    pub fn name(&mut self, target: Id, name: &str) {
        let mut ops = vec![target];
        ops.extend(encode_string_words(name));
        push_inst(&mut self.debug_names, OP_NAME, &ops);
    }

    pub fn member_name(&mut self, struct_ty: Id, member: u32, name: &str) {
        let mut ops = vec![struct_ty, member];
        ops.extend(encode_string_words(name));
        push_inst(&mut self.debug_names, OP_MEMBER_NAME, &ops);
    }

    pub fn decorate(&mut self, target: Id, dec: u32, args: &[u32]) {
        let mut ops = Vec::with_capacity(2 + args.len());
        ops.push(target);
        ops.push(dec);
        ops.extend_from_slice(args);
        push_inst(&mut self.decorations, OP_DECORATE, &ops);
    }

    pub fn member_decorate(&mut self, struct_ty: Id, member: u32, dec: u32, args: &[u32]) {
        let mut ops = Vec::with_capacity(3 + args.len());
        ops.push(struct_ty);
        ops.push(member);
        ops.push(dec);
        ops.extend_from_slice(args);
        push_inst(&mut self.decorations, OP_MEMBER_DECORATE, &ops);
    }

    pub fn ty_void(&mut self) -> Id {
        if let Some(&id) = self.type_cache.get(&TypeKey::Void) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(&mut self.types_consts_globals, OP_TYPE_VOID, &[id]);
        self.type_cache.insert(TypeKey::Void, id);
        id
    }

    pub fn ty_bool(&mut self) -> Id {
        if let Some(&id) = self.type_cache.get(&TypeKey::Bool) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(&mut self.types_consts_globals, OP_TYPE_BOOL, &[id]);
        self.type_cache.insert(TypeKey::Bool, id);
        id
    }

    pub fn ty_int(&mut self, bits: u32, signed: bool) -> Id {
        match bits {
            8 => self.add_capability(CAP_INT8),
            16 => self.add_capability(CAP_INT16),
            64 => self.add_capability(CAP_INT64),
            _ => {}
        }
        let s = u32::from(signed);
        let key = TypeKey::Int(bits, s);
        if let Some(&id) = self.type_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(&mut self.types_consts_globals, OP_TYPE_INT, &[id, bits, s]);
        self.type_cache.insert(key, id);
        id
    }

    pub fn ty_u8(&mut self) -> Id {
        self.ty_int(8, false)
    }

    pub fn ty_u16(&mut self) -> Id {
        self.ty_int(16, false)
    }

    pub fn ty_u32(&mut self) -> Id {
        self.ty_int(32, false)
    }

    pub fn ty_i32(&mut self) -> Id {
        self.ty_int(32, true)
    }

    pub fn ty_u64(&mut self) -> Id {
        self.ty_int(64, false)
    }

    pub fn ty_i64(&mut self) -> Id {
        self.ty_int(64, true)
    }

    pub fn ty_float(&mut self, bits: u32) -> Id {
        match bits {
            16 => self.add_capability(CAP_FLOAT16),
            64 => self.add_capability(CAP_FLOAT64),
            _ => {}
        }
        let key = TypeKey::Float(bits);
        if let Some(&id) = self.type_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(&mut self.types_consts_globals, OP_TYPE_FLOAT, &[id, bits]);
        self.type_cache.insert(key, id);
        id
    }

    pub fn ty_f16(&mut self) -> Id {
        self.ty_float(16)
    }

    pub fn ty_f32(&mut self) -> Id {
        self.ty_float(32)
    }

    pub fn ty_vec(&mut self, elem_ty: Id, len: u32) -> Id {
        let key = TypeKey::Vec(elem_ty, len);
        if let Some(&id) = self.type_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_VECTOR,
            &[id, elem_ty, len],
        );
        self.type_cache.insert(key, id);
        id
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ty_image(
        &mut self,
        sampled_ty: Id,
        dim: u32,
        depth: u32,
        arrayed: u32,
        ms: u32,
        sampled: u32,
        format: u32,
    ) -> Id {
        let key = TypeKey::Image(sampled_ty, dim, depth, arrayed, ms, sampled, format);
        if let Some(&id) = self.type_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_IMAGE,
            &[id, sampled_ty, dim, depth, arrayed, ms, sampled, format],
        );
        self.type_cache.insert(key, id);
        id
    }

    pub fn ty_accel_struct(&mut self) -> Id {
        self.add_capability(CAP_RAY_QUERY_KHR);
        self.add_extension("SPV_KHR_ray_query");
        if let Some(&id) = self.type_cache.get(&TypeKey::AccelStruct) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_ACCELERATION_STRUCTURE_KHR,
            &[id],
        );
        self.type_cache.insert(TypeKey::AccelStruct, id);
        id
    }

    pub fn ty_ray_query(&mut self) -> Id {
        self.add_capability(CAP_RAY_QUERY_KHR);
        self.add_extension("SPV_KHR_ray_query");
        if let Some(&id) = self.type_cache.get(&TypeKey::RayQuery) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(&mut self.types_consts_globals, OP_TYPE_RAY_QUERY_KHR, &[id]);
        self.type_cache.insert(TypeKey::RayQuery, id);
        id
    }

    pub fn ty_sampler(&mut self) -> Id {
        if let Some(&id) = self.type_cache.get(&TypeKey::Sampler) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(&mut self.types_consts_globals, OP_TYPE_SAMPLER, &[id]);
        self.type_cache.insert(TypeKey::Sampler, id);
        id
    }

    pub fn ty_sampled_image(&mut self, image_ty: Id) -> Id {
        let key = TypeKey::SampledImage(image_ty);
        if let Some(&id) = self.type_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_SAMPLED_IMAGE,
            &[id, image_ty],
        );
        self.type_cache.insert(key, id);
        id
    }

    pub fn ty_array(&mut self, elem_ty: Id, len_const_id: Id) -> Id {
        let key = TypeKey::Array(elem_ty, len_const_id);
        if let Some(&id) = self.type_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_ARRAY,
            &[id, elem_ty, len_const_id],
        );
        self.type_cache.insert(key, id);
        id
    }

    pub fn ty_runtime_array(&mut self, elem_ty: Id, stride: u32) -> Id {
        let key = TypeKey::RuntimeArray(elem_ty, stride);
        if let Some(&id) = self.type_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_RUNTIME_ARRAY,
            &[id, elem_ty],
        );
        if stride > 0 {
            self.decorate(id, DEC_ARRAY_STRIDE, &[stride]);
        }
        self.type_cache.insert(key, id);
        id
    }

    /// Deduplicated value struct type so identical LIR structs always share one SPIR-V type ID.
    pub fn ty_struct(&mut self, fields: &[Id]) -> Id {
        let key = TypeKey::Struct(fields.to_vec(), 0);
        if let Some(&id) = self.type_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(1 + fields.len());
        ops.push(id);
        ops.extend_from_slice(fields);
        push_inst(&mut self.types_consts_globals, OP_TYPE_STRUCT, &ops);
        self.type_cache.insert(key, id);
        id
    }

    pub fn ty_struct_unique(&mut self, fields: &[Id]) -> Id {
        let tag = self.struct_tag;
        self.struct_tag += 1;
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(1 + fields.len());
        ops.push(id);
        ops.extend_from_slice(fields);
        push_inst(&mut self.types_consts_globals, OP_TYPE_STRUCT, &ops);
        self.type_cache
            .insert(TypeKey::Struct(fields.to_vec(), tag), id);
        id
    }

    pub fn ty_ptr(&mut self, storage_class: u32, pointee: Id) -> Id {
        let key = TypeKey::Pointer(storage_class, pointee);
        if let Some(&id) = self.type_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_POINTER,
            &[id, storage_class, pointee],
        );
        self.type_cache.insert(key, id);
        id
    }

    pub fn ty_func(&mut self, ret: Id, params: &[Id]) -> Id {
        let key = TypeKey::Func(ret, params.to_vec());
        if let Some(&id) = self.type_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(2 + params.len());
        ops.push(id);
        ops.push(ret);
        ops.extend_from_slice(params);
        push_inst(&mut self.types_consts_globals, OP_TYPE_FUNCTION, &ops);
        self.type_cache.insert(key, id);
        id
    }

    pub fn const_bool(&mut self, val: bool) -> Id {
        let key = ConstKey::Bool(val);
        if let Some(&id) = self.const_cache.get(&key) {
            return id;
        }
        let ty = self.ty_bool();
        let id = self.alloc_id();
        let op = if val {
            OP_CONSTANT_TRUE
        } else {
            OP_CONSTANT_FALSE
        };
        push_inst(&mut self.types_consts_globals, op, &[ty, id]);
        self.const_cache.insert(key, id);
        id
    }

    pub fn const_u32(&mut self, val: u32) -> Id {
        let ty = self.ty_u32();
        self.const_scalar32(ty, val)
    }

    pub fn const_i32(&mut self, val: i32) -> Id {
        let ty = self.ty_i32();
        self.const_scalar32(ty, val as u32)
    }

    pub fn const_u64(&mut self, val: u64) -> Id {
        let ty = self.ty_u64();
        self.const_scalar64(ty, val)
    }

    pub fn lookup_const_u32(&self, id: Id) -> Option<u32> {
        self.const_u32_rev.get(&id).copied()
    }

    pub fn lookup_const_u64(&self, id: Id) -> Option<u64> {
        self.const_u64_rev.get(&id).copied()
    }

    pub fn const_f32(&mut self, val: f32) -> Id {
        let ty = self.ty_f32();
        self.const_scalar32(ty, val.to_bits())
    }

    pub fn const_f16(&mut self, bits: u16) -> Id {
        let ty = self.ty_f16();
        self.const_scalar32(ty, bits as u32)
    }

    pub fn const_scalar32(&mut self, ty: Id, bits: u32) -> Id {
        let key = ConstKey::Scalar32(ty, bits);
        if let Some(&id) = self.const_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(&mut self.types_consts_globals, OP_CONSTANT, &[ty, id, bits]);
        self.const_cache.insert(key, id);
        if self.type_cache.get(&TypeKey::Int(32, 0)) == Some(&ty) {
            self.const_u32_rev.insert(id, bits);
        }
        id
    }

    pub fn const_scalar64(&mut self, ty: Id, bits: u64) -> Id {
        let key = ConstKey::Scalar64(ty, bits);
        if let Some(&id) = self.const_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        let lo = bits as u32;
        let hi = (bits >> 32) as u32;
        push_inst(
            &mut self.types_consts_globals,
            OP_CONSTANT,
            &[ty, id, lo, hi],
        );
        self.const_cache.insert(key, id);
        if self.type_cache.get(&TypeKey::Int(64, 0)) == Some(&ty) {
            self.const_u64_rev.insert(id, bits);
        }
        id
    }

    pub fn const_null(&mut self, ty: Id) -> Id {
        let key = ConstKey::Null(ty);
        if let Some(&id) = self.const_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(&mut self.types_consts_globals, OP_CONSTANT_NULL, &[ty, id]);
        self.const_cache.insert(key, id);
        id
    }

    pub fn const_composite(&mut self, ty: Id, elems: &[Id]) -> Id {
        let key = ConstKey::Composite(ty, elems.to_vec());
        if let Some(&id) = self.const_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(2 + elems.len());
        ops.push(ty);
        ops.push(id);
        ops.extend_from_slice(elems);
        push_inst(&mut self.types_consts_globals, OP_CONSTANT_COMPOSITE, &ops);
        self.const_cache.insert(key, id);
        id
    }

    pub fn spec_const_u32(&mut self, spec_id: u32, default_val: u32) -> Id {
        let ty = self.ty_u32();
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_SPEC_CONSTANT,
            &[ty, id, default_val],
        );
        self.decorate(id, DEC_SPEC_ID, &[spec_id]);
        id
    }

    pub fn spec_const_bool(&mut self, spec_id: u32, default_val: bool) -> Id {
        let ty = self.ty_bool();
        let id = self.alloc_id();
        let op = if default_val {
            OP_SPEC_CONSTANT_TRUE
        } else {
            OP_SPEC_CONSTANT_FALSE
        };
        push_inst(&mut self.types_consts_globals, op, &[ty, id]);
        self.decorate(id, DEC_SPEC_ID, &[spec_id]);
        id
    }

    pub fn spec_const_scalar32(&mut self, ty: Id, spec_id: u32, default_bits: u32) -> Id {
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_SPEC_CONSTANT,
            &[ty, id, default_bits],
        );
        self.decorate(id, DEC_SPEC_ID, &[spec_id]);
        id
    }

    pub fn spec_const_scalar64(&mut self, ty: Id, spec_id: u32, default_bits: u64) -> Id {
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_SPEC_CONSTANT,
            &[ty, id, default_bits as u32, (default_bits >> 32) as u32],
        );
        self.decorate(id, DEC_SPEC_ID, &[spec_id]);
        id
    }

    pub fn spec_const_composite(&mut self, ty: Id, elems: &[Id]) -> Id {
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(2 + elems.len());
        ops.push(ty);
        ops.push(id);
        ops.extend_from_slice(elems);
        push_inst(
            &mut self.types_consts_globals,
            OP_SPEC_CONSTANT_COMPOSITE,
            &ops,
        );
        id
    }

    pub fn global_var(&mut self, ptr_ty: Id, storage_class: u32, init: Option<Id>) -> Id {
        let id = self.alloc_id();
        match init {
            Some(init_id) => push_inst(
                &mut self.types_consts_globals,
                OP_VARIABLE,
                &[ptr_ty, id, storage_class, init_id],
            ),
            None => push_inst(
                &mut self.types_consts_globals,
                OP_VARIABLE,
                &[ptr_ty, id, storage_class],
            ),
        }
        self.add_interface_var(id);
        id
    }

    pub fn append_function_words(&mut self, words: &[u32]) {
        self.functions.extend_from_slice(words);
    }

    /// Assemble the final SPIR-V 1.5 binary word stream in canonical section order.
    pub fn finish(self) -> Vec<u32> {
        let mut out = Vec::with_capacity(
            32 + self.decorations.len() + self.types_consts_globals.len() + self.functions.len(),
        );
        // Header (5 words)
        out.push(SPV_MAGIC);
        out.push(SPV_VERSION_1_5);
        out.push(SPV_GENERATOR_AIR2);
        out.push(self.next_id);
        out.push(0);

        // 1. Capabilities
        for cap in &self.capabilities {
            push_inst(&mut out, OP_CAPABILITY, &[*cap]);
        }

        // 2. Extensions
        for ext in &self.extensions {
            let words = encode_string_words(ext);
            push_inst(&mut out, OP_EXTENSION, &words);
        }

        // 3. ExtInstImport ("GLSL.std.450")
        {
            let mut ops = vec![self.glsl_ext_id];
            ops.extend(encode_string_words("GLSL.std.450"));
            push_inst(&mut out, OP_EXT_INST_IMPORT, &ops);
        }

        // 4. MemoryModel PhysicalStorageBuffer64 GLSL450
        push_inst(
            &mut out,
            OP_MEMORY_MODEL,
            &[ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64, MEM_MODEL_GLSL450],
        );

        // 5. EntryPoint
        {
            let mut ops = vec![self.exec_model, self.entry_func_id];
            ops.extend(encode_string_words(&self.entry_point_name));
            for &vid in &self.interface_vars {
                ops.push(vid);
            }
            push_inst(&mut out, OP_ENTRY_POINT, &ops);
        }

        // 6. ExecutionModes
        out.extend_from_slice(&self.execution_modes);

        // 7. Debug names
        out.extend_from_slice(&self.debug_names);

        // 8. Annotations (Decorate / MemberDecorate)
        out.extend_from_slice(&self.decorations);

        // 9. Types, Constants, SpecConstants, Global Variables
        out.extend_from_slice(&self.types_consts_globals);

        // 10. Functions
        out.extend_from_slice(&self.functions);

        out
    }
}
