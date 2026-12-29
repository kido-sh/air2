/*
 * Copyright (c) 2026 The kido authors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "msl2glsl.h"
#include "air2.h"

#include <ctype.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Bounded recursion and structural nesting limits for untrusted MSL input. */
#define MSL_MAX_RECURSION_DEPTH 64u
#define MSL_MAX_NESTING_DEPTH   128u
#define MSL_MAX_TYPE_DEPTH      16u
#define MSL_MAX_TYPE_VISITS     256u

_Static_assert(MSL_LOCAL_SIZE_ID_X == AIR2_LOCAL_SIZE_ID_BASE, "LocalSizeId base parity");
_Static_assert(MSL_TEX_BIND_BASE == AIR2_TEX_BIND_BASE, "texture binding base parity");
_Static_assert(MSL_SAMP_BIND_BASE == AIR2_SAMP_BIND_BASE, "sampler binding base parity");

typedef struct {
  char *data;
  size_t len;
  size_t cap;
  bool oom;
} strbuf_t;

static void sb_init(strbuf_t *sb) {
  memset(sb, 0, sizeof(*sb));
}

static void sb_free(strbuf_t *sb) {
  free(sb->data);
  memset(sb, 0, sizeof(*sb));
}

static bool sb_reserve(strbuf_t *sb, size_t extra) {
  if (sb->oom) return false;
  if (extra > SIZE_MAX - sb->len - 1) {
    sb->oom = true;
    return false;
  }
  size_t need = sb->len + extra + 1;
  if (need <= sb->cap) return true;
  size_t cap = sb->cap ? sb->cap : 1024;
  while (cap < need) {
    if (cap > SIZE_MAX / 2) {
      cap = need;
      break;
    }
    cap *= 2;
  }
  char *p = realloc(sb->data, cap);
  if (!p) {
    sb->oom = true;
    return false;
  }
  sb->data = p;
  sb->cap = cap;
  return true;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 3, 4)))
#endif
static void set_err(char *err_buf, size_t err_cap, const char *fmt, ...) {
  if (!err_buf || err_cap == 0) return;
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(err_buf, err_cap, fmt, ap);
  va_end(ap);
}

static void sb_append_n(strbuf_t *sb, const char *s, size_t n) {
  if (!s || n == 0 || !sb_reserve(sb, n)) return;
  memcpy(sb->data + sb->len, s, n);
  sb->len += n;
  sb->data[sb->len] = '\0';
}

static void sb_append(strbuf_t *sb, const char *s) {
  sb_append_n(sb, s, strlen(s));
}

static void sb_append_c(strbuf_t *sb, char c) {
  sb_append_n(sb, &c, 1);
}

static void sb_printf(strbuf_t *sb, const char *fmt, ...) {
  char tmp[1024];
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
  va_end(ap);
  if (n > 0) {
    if ((size_t)n < sizeof(tmp)) {
      sb_append_n(sb, tmp, (size_t)n);
    } else if (sb_reserve(sb, (size_t)n)) {
      va_list ap2;
      va_start(ap2, fmt);
      vsnprintf(sb->data + sb->len, (size_t)n + 1, fmt, ap2);
      va_end(ap2);
      sb->len += (size_t)n;
    }
  }
}

static bool is_ident_start(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

static bool is_ident_char(char c) {
  return is_ident_start(c) || (c >= '0' && c <= '9');
}

static void skip_ws_and_comments(const char *s, size_t len, size_t *pos) {
  size_t i = *pos;
  while (i < len) {
    if (isspace((unsigned char)s[i])) {
      i++;
    } else if (i + 1 < len && s[i] == '/' && s[i + 1] == '/') {
      i += 2;
      while (i < len && s[i] != '\n') i++;
    } else if (i + 1 < len && s[i] == '/' && s[i + 1] == '*') {
      i += 2;
      while (i + 1 < len && !(s[i] == '*' && s[i + 1] == '/')) i++;
      i = (i + 1 < len) ? (i + 2) : len;
    } else {
      break;
    }
  }
  *pos = i;
}

/*
 * Normalize line endings (\r\n and bare \r -> \n), reject unsafe control bytes
 * (\0, \v, \f, etc.), iteratively splice all backslash-newline continuations,
 * and strip C/C++ comments. Always NUL-terminates out->data.
 */
static bool strip_comments(const char *src, size_t len, strbuf_t *out) {
  sb_init(out);
  if (!src && len > 0) return false;
  if (!sb_reserve(out, len)) return false;
  out->data[0] = '\0';

  /* Pass 1: reject control bytes, normalize all CR/CRLF to LF, iteratively splice \\\n. */
  strbuf_t spliced;
  sb_init(&spliced);
  if (!sb_reserve(&spliced, len)) {
    sb_free(out);
    return false;
  }
  spliced.data[0] = '\0';
  for (size_t i = 0; i < len;) {
    unsigned char uc = (unsigned char)src[i];
    if ((uc < 0x20u && uc != '\t' && uc != '\n' && uc != '\r') || uc == 0x7fu) {
      sb_free(&spliced);
      sb_free(out);
      return false;
    }
    char c;
    if (uc == '\r') {
      if (i + 1 < len && src[i + 1] == '\n') i += 2;
      else i += 1;
      c = '\n';
    } else {
      c = src[i++];
    }
    if (c == '\n' && spliced.len > 0 && spliced.data[spliced.len - 1] == '\\') {
      spliced.len--;
      spliced.data[spliced.len] = '\0';
      continue;
    }
    sb_append_c(&spliced, c);
  }
  if (spliced.oom) {
    sb_free(&spliced);
    sb_free(out);
    return false;
  }

  /* Pass 2: strip comments while preserving string/char literals. */
  const char *s = spliced.data;
  size_t slen = spliced.len;
  size_t i = 0;
  while (i < slen) {
    if (s[i] == '"' || s[i] == '\'') {
      char q = s[i];
      sb_append_c(out, s[i++]);
      while (i < slen) {
        char c = s[i++];
        sb_append_c(out, c);
        if (c == '\\' && i < slen) {
          sb_append_c(out, s[i++]);
        } else if (c == q) {
          break;
        }
      }
    } else if (i + 1 < slen && s[i] == '/' && s[i + 1] == '/') {
      i += 2;
      while (i < slen && s[i] != '\n') i++;
    } else if (i + 1 < slen && s[i] == '/' && s[i + 1] == '*') {
      i += 2;
      while (i + 1 < slen && !(s[i] == '*' && s[i + 1] == '/')) {
        if (s[i] == '\n') sb_append_c(out, '\n');
        i++;
      }
      i = (i + 1 < slen) ? (i + 2) : slen;
      sb_append_c(out, ' ');
    } else {
      sb_append_c(out, s[i++]);
    }
  }
  sb_free(&spliced);
  if (out->oom) {
    sb_free(out);
    return false;
  }
  return true;
}

/* Length-bounded byte substring search that never reads past hay + hay_len. */
static const char *find_substr_n(const char *hay, size_t hay_len, const char *needle) {
  if (!hay || !needle) return NULL;
  size_t nlen = strlen(needle);
  if (nlen == 0) return hay;
  if (hay_len < nlen) return NULL;
  const char *p = hay;
  const char *end = hay + (hay_len - nlen) + 1;
  while (p < end) {
    const char *hit = memchr(p, (unsigned char)needle[0], (size_t)(end - p));
    if (!hit) return NULL;
    if (nlen == 1 || memcmp(hit + 1, needle + 1, nlen - 1) == 0) return hit;
    p = hit + 1;
  }
  return NULL;
}

static bool match_word_at(const char *s, size_t len, size_t pos, const char *word) {
  if (!s || !word || pos > len) return false;
  size_t wl = strlen(word);
  if (wl > len - pos) return false;
  if (pos > 0 && is_ident_char(s[pos - 1])) return false;
  if (pos + wl < len && is_ident_char(s[pos + wl])) return false;
  return memcmp(s + pos, word, wl) == 0;
}

static bool has_forbidden_include_ext(const char *s, size_t len) {
  if (!s || len == 0) return false;
  return find_substr_n(s, len, "GL_GOOGLE_") != NULL ||
         find_substr_n(s, len, "GL_ARB_shading_language_include") != NULL;
}

/* Enforce bounded delimiter nesting depth across braces, parens, and brackets. */
static bool check_delimiter_nesting(const char *s,
                                    size_t len,
                                    size_t max_depth,
                                    char *err_buf,
                                    size_t err_cap) {
  if (!s || len == 0) return true;
  size_t brace = 0;
  size_t paren = 0;
  size_t bracket = 0;
  for (size_t i = 0; i < len; i++) {
    char c = s[i];
    if (c == '"' || c == '\'') {
      char q = c;
      i++;
      while (i < len) {
        if (s[i] == '\\' && i + 1 < len) {
          i += 2;
          continue;
        }
        if (s[i] == q) break;
        i++;
      }
      continue;
    }
    if (c == '/' && i + 1 < len && s[i + 1] == '/') {
      i += 2;
      while (i < len && s[i] != '\n') i++;
      continue;
    }
    if (c == '/' && i + 1 < len && s[i + 1] == '*') {
      i += 2;
      while (i + 1 < len && !(s[i] == '*' && s[i + 1] == '/')) i++;
      if (i + 1 < len) i++;
      continue;
    }
    if (c == '{') {
      brace++;
    } else if (c == '}') {
      if (brace > 0) brace--;
    } else if (c == '(') {
      paren++;
    } else if (c == ')') {
      if (paren > 0) paren--;
    } else if (c == '[') {
      bracket++;
    } else if (c == ']') {
      if (bracket > 0) bracket--;
    }
    if (brace + paren + bracket > max_depth) {
      set_err(err_buf, err_cap, "delimiter nesting depth exceeds limit (%zu)", max_depth);
      return false;
    }
  }
  return true;
}

static bool is_allowed_user_directive(const char *s, size_t le, size_t d) {
  return match_word_at(s, le, d, "define") || match_word_at(s, le, d, "undef") ||
         match_word_at(s, le, d, "if") || match_word_at(s, le, d, "ifdef") ||
         match_word_at(s, le, d, "ifndef") || match_word_at(s, le, d, "elif") ||
         match_word_at(s, le, d, "else") || match_word_at(s, le, d, "endif");
}

/*
 * Sanitize preprocessor directives across the entire comment-stripped MSL source.
 * Blocks GL_GOOGLE_include_directive, GL_ARB_shading_language_include, arbitrary
 * #include, #extension, #version, #line, and strips benign Metal headers and #pragma.
 */
static bool sanitize_directives(const char *s, size_t len, strbuf_t *out, char *err_buf, size_t err_cap) {
  sb_init(out);
  if (!sb_reserve(out, len)) {
    set_err(err_buf, err_cap, "out of memory sanitizing MSL directives");
    return false;
  }
  out->data[0] = '\0';

  if (has_forbidden_include_ext(s, len)) {
    set_err(err_buf, err_cap, "forbidden GLSL extension token in MSL source");
    sb_free(out);
    return false;
  }

  size_t pp_depth = 0;
  size_t i = 0;
  while (i < len) {
    size_t ls = i;
    while (i < len && s[i] != '\n') i++;
    size_t le = i;
    if (i < len && s[i] == '\n') i++;

    size_t p = ls;
    while (p < le && isspace((unsigned char)s[p])) p++;
    if (p < le && s[p] == '#') {
      size_t d = p + 1;
      while (d < le && isspace((unsigned char)s[d])) d++;
      if (match_word_at(s, le, d, "include")) {
        size_t a = d + 7;
        while (a < le && isspace((unsigned char)s[a])) a++;
        /* Only allow and strip standard Metal system headers like <metal_stdlib>. */
        if (a < le && s[a] == '<' && (le - a) > 7 && memcmp(s + a + 1, "metal_", 6) == 0) {
          sb_append_c(out, '\n');
          continue;
        }
        set_err(err_buf, err_cap, "arbitrary #include directives are not permitted");
        sb_free(out);
        return false;
      }
      if (match_word_at(s, le, d, "pragma")) {
        sb_append_c(out, '\n');
        continue;
      }
      if (is_allowed_user_directive(s, le, d)) {
        if (match_word_at(s, le, d, "if") ||
            match_word_at(s, le, d, "ifdef") ||
            match_word_at(s, le, d, "ifndef")) {
          if (++pp_depth > MSL_MAX_NESTING_DEPTH) {
            set_err(err_buf, err_cap, "preprocessor conditional nesting depth exceeds limit (%u)",
                    (unsigned)MSL_MAX_NESTING_DEPTH);
            sb_free(out);
            return false;
          }
        } else if (match_word_at(s, le, d, "endif")) {
          if (pp_depth > 0) pp_depth--;
        }
        sb_append_n(out, s + ls, i - ls);
        continue;
      }
      set_err(err_buf, err_cap, "unsupported preprocessor directive in MSL source");
      sb_free(out);
      return false;
    }
    sb_append_n(out, s + ls, i - ls);
  }
  if (out->oom) {
    set_err(err_buf, err_cap, "out of memory sanitizing MSL directives");
    sb_free(out);
    return false;
  }
  if (!check_delimiter_nesting(out->data, out->len, MSL_MAX_NESTING_DEPTH, err_buf, err_cap)) {
    sb_free(out);
    return false;
  }
  return true;
}

/* Defense-in-depth verification on user-derived GLSL output after the fixed preamble. */
static bool verify_emitted_user_glsl(const char *s, size_t len, char *err_buf, size_t err_cap) {
  if (has_forbidden_include_ext(s, len)) {
    set_err(err_buf, err_cap, "forbidden GLSL extension token in translated output");
    return false;
  }
  for (size_t i = 0; i < len; i++) {
    unsigned char uc = (unsigned char)s[i];
    if ((uc < 0x20u && uc != '\t' && uc != '\n') || uc == 0x7fu) {
      set_err(err_buf, err_cap, "forbidden control character in translated output");
      return false;
    }
    if (uc == '\\' && i + 1 < len && s[i + 1] == '\n') {
      set_err(err_buf, err_cap, "forbidden line continuation in translated output");
      return false;
    }
  }
  size_t i = 0;
  while (i < len) {
    size_t ls = i;
    while (i < len && s[i] != '\n') i++;
    size_t le = i;
    if (i < len && s[i] == '\n') i++;
    size_t p = ls;
    while (p < le && isspace((unsigned char)s[p])) p++;
    if (p < le && s[p] == '#') {
      size_t d = p + 1;
      while (d < le && isspace((unsigned char)s[d])) d++;
      if (!is_allowed_user_directive(s, le, d)) {
        set_err(err_buf, err_cap, "forbidden preprocessor directive in translated output");
        return false;
      }
    }
  }
  return true;
}

static bool validate_macros(const msl_macro_t *macros, size_t num_macros, char *err_buf, size_t err_cap) {
  if (num_macros > 0 && !macros) {
    set_err(err_buf, err_cap, "invalid preprocessor macro list");
    return false;
  }
  for (size_t i = 0; i < num_macros; i++) {
    const msl_macro_t *m = &macros[i];
    if (!m->key || m->key_len == 0 || m->key_len > 128 || !is_ident_start(m->key[0])) {
      set_err(err_buf, err_cap, "invalid preprocessor macro key");
      return false;
    }
    for (size_t k = 0; k < m->key_len; k++) {
      if (!is_ident_char(m->key[k])) {
        set_err(err_buf, err_cap, "invalid character in preprocessor macro key");
        return false;
      }
    }
    if (has_forbidden_include_ext(m->key, m->key_len)) {
      set_err(err_buf, err_cap, "forbidden macro key");
      return false;
    }
    if (m->val_len > 0 && !m->val) {
      set_err(err_buf, err_cap, "invalid preprocessor macro value");
      return false;
    }
    if (m->val && m->val_len > 0) {
      for (size_t k = 0; k < m->val_len; k++) {
        unsigned char uc = (unsigned char)m->val[k];
        if ((uc < 0x20u && uc != '\t') || uc == 0x7fu) {
          set_err(err_buf, err_cap, "invalid control byte in macro value");
          return false;
        }
      }
      if (m->val[m->val_len - 1] == '\\') {
        set_err(err_buf, err_cap, "trailing backslash in macro value");
        return false;
      }
      if (has_forbidden_include_ext(m->val, m->val_len)) {
        set_err(err_buf, err_cap, "forbidden macro value");
        return false;
      }
      if (!check_delimiter_nesting(m->val, m->val_len, MSL_MAX_NESTING_DEPTH, err_buf, err_cap)) {
        return false;
      }
    }
  }
  return true;
}

static bool find_matching_delim(const char *s,
                                size_t len,
                                size_t open_pos,
                                char open_c,
                                char close_c,
                                size_t *out_close,
                                bool *out_depth_exceeded) {
  if (out_depth_exceeded) *out_depth_exceeded = false;
  if (!s || open_pos >= len || s[open_pos] != open_c) return false;
  size_t depth = 0;
  for (size_t i = open_pos; i < len; i++) {
    if (s[i] == '"' || s[i] == '\'') {
      char q = s[i++];
      while (i < len) {
        if (s[i] == '\\' && i + 1 < len) {
          i += 2;
          continue;
        }
        if (s[i] == q) break;
        i++;
      }
      continue;
    }
    if (s[i] == open_c) {
      if (++depth > MSL_MAX_NESTING_DEPTH) {
        if (out_depth_exceeded) *out_depth_exceeded = true;
        return false;
      }
    } else if (s[i] == close_c) {
      depth--;
      if (depth == 0) {
        *out_close = i;
        return true;
      }
    }
  }
  return false;
}

static bool parse_uint_in_parens_n(const char *s, size_t len, unsigned long *out_val) {
  if (!s || !out_val) return false;
  size_t i = 0;
  while (i < len && (s[i] == ' ' || s[i] == '\t')) i++;
  if (i >= len || !isdigit((unsigned char)s[i])) return false;
  unsigned long v = 0;
  while (i < len && isdigit((unsigned char)s[i])) {
    unsigned long digit = (unsigned long)(s[i] - '0');
    if (v > (ULONG_MAX - digit) / 10ul) return false;
    v = v * 10ul + digit;
    i++;
  }
  while (i < len && (s[i] == ' ' || s[i] == '\t')) i++;
  if (i >= len || s[i] != ')') return false;
  *out_val = v;
  return true;
}

static bool parse_uint_in_parens(const char *s, unsigned long *out_val) {
  if (!s) return false;
  return parse_uint_in_parens_n(s, strlen(s), out_val);
}

/* Trim leading/trailing whitespace into dst (NUL-terminated). */
static void trim_copy(const char *s, size_t len, char *dst, size_t dst_cap) {
  if (dst_cap == 0) return;
  if (!s || len == 0) {
    dst[0] = '\0';
    return;
  }
  while (len > 0 && isspace((unsigned char)*s)) { s++; len--; }
  while (len > 0 && isspace((unsigned char)s[len - 1])) len--;
  if (len >= dst_cap) len = dst_cap - 1;
  if (len > 0) memcpy(dst, s, len);
  dst[len] = '\0';
}

typedef struct {
  bool uses_fp16;
  bool uses_int16;
  bool uses_int8;
  bool uses_int64;
  bool uses_subgroup;
  bool uses_samplerless_tex;
} ext_flags_t;

typedef struct {
  char from[64];
  char to[96];
} ident_remap_t;

typedef struct {
  char msl_name[64];
  char glsl_name[64];
  char sampler_ctor[32];        /* e.g. "sampler2D", "usampler2D", "samplerCube" */
  char shadow_ctor[32];         /* e.g. "sampler2DShadow" */
  char coord_ivec[16];          /* e.g. "ivec2", "ivec3", "int" */
  bool is_storage;
  bool is_depth;
} tex_binding_t;

typedef struct {
  char name[64];
  char glsl_type[64];
  size_t array_len;
  bool is_position;
  bool is_point_size;
  bool is_flat;
  bool is_depth;
  bool has_attr_idx;
  uint32_t attr_idx;
  bool has_color_idx;
  uint32_t color_idx;
  bool has_user_loc;
  uint32_t user_loc;
} msl_struct_field_t;

#define MSL_MAX_STRUCT_FIELDS 32u
#define MSL_MAX_STRUCTS 64u

typedef struct {
  char name[64];
  msl_struct_field_t fields[MSL_MAX_STRUCT_FIELDS];
  size_t num_fields;
} msl_struct_t;

typedef struct {
  char name[128];
  msl_stage_t stage;
  char ret_type_raw[128];
  char ret_attr[128];
  size_t start;
  size_t params_open;
  size_t params_close;
  size_t body_open;
  size_t body_close;
} fn_span_t;

static const char *map_msl_ident(const char *tok, size_t len, ext_flags_t *ext) {
  static const struct {
    const char *msl;
    const char *glsl;
    int flag;
  } table[] = {
      {"half", "float16_t", 1},
      {"half2", "f16vec2", 1},
      {"half3", "f16vec3", 1},
      {"half4", "f16vec4", 1},
      {"half2x2", "f16mat2", 1},
      {"half3x3", "f16mat3", 1},
      {"half4x4", "f16mat4", 1},
      {"float2", "vec2", 0},
      {"float3", "vec3", 0},
      {"float4", "vec4", 0},
      {"float2x2", "mat2", 0},
      {"float2x3", "mat2x3", 0},
      {"float2x4", "mat2x4", 0},
      {"float3x2", "mat3x2", 0},
      {"float3x3", "mat3", 0},
      {"float3x4", "mat3x4", 0},
      {"float4x2", "mat4x2", 0},
      {"float4x3", "mat4x3", 0},
      {"float4x4", "mat4", 0},
      {"int2", "ivec2", 0},
      {"int3", "ivec3", 0},
      {"int4", "ivec4", 0},
      {"uint2", "uvec2", 0},
      {"uint3", "uvec3", 0},
      {"uint4", "uvec4", 0},
      {"bool2", "bvec2", 0},
      {"bool3", "bvec3", 0},
      {"bool4", "bvec4", 0},
      {"ushort", "uint16_t", 2},
      {"ushort2", "u16vec2", 2},
      {"ushort3", "u16vec3", 2},
      {"ushort4", "u16vec4", 2},
      {"short", "int16_t", 2},
      {"short2", "i16vec2", 2},
      {"short3", "i16vec3", 2},
      {"short4", "i16vec4", 2},
      {"uchar", "uint8_t", 3},
      {"uchar2", "u8vec2", 3},
      {"uchar3", "u8vec3", 3},
      {"uchar4", "u8vec4", 3},
      {"char", "int8_t", 3},
      {"char2", "i8vec2", 3},
      {"char3", "i8vec3", 3},
      {"char4", "i8vec4", 3},
      {"ulong", "uint64_t", 4},
      {"long", "int64_t", 4},
      {"atomic_uint", "uint", 0},
      {"atomic_int", "int", 0},
      {"rsqrt", "inversesqrt", 0},
      {"dfdx", "dFdx", 0},
      {"dfdy", "dFdy", 0},
      {"fmod", "mod", 0},
      {"atan2", "atan", 0},
      {"simd_sum", "subgroupAdd", 5},
      {"simd_max", "subgroupMax", 5},
      {"simd_min", "subgroupMin", 5},
      {"simd_broadcast", "subgroupBroadcast", 5},
      {"simd_shuffle", "subgroupShuffle", 5},
      {"simd_shuffle_xor", "subgroupShuffleXor", 5},
      {"simd_shuffle_down", "subgroupShuffleDown", 5},
      {"simd_shuffle_up", "subgroupShuffleUp", 5},
      {"simd_prefix_exclusive_sum", "subgroupExclusiveAdd", 5},
      {"simd_prefix_inclusive_sum", "subgroupInclusiveAdd", 5},
      {"simd_ballot", "subgroupBallot", 5},
      {"simd_vote", "uvec4", 5},
      {"constexpr", "const", 0},
      /* Escape GLSL-reserved keywords that are ordinary identifiers in Metal/C++ */
      {"flat", "_msl_flat", 0},
      {"smooth", "_msl_smooth", 0},
      {"centroid", "_msl_centroid", 0},
      {"sample", "_msl_sample", 0},
      {"patch", "_msl_patch", 0},
      {"input", "_msl_input", 0},
      {"output", "_msl_output", 0},
      {"filter", "_msl_filter", 0},
      {"active", "_msl_active", 0},
      {"common", "_msl_common", 0},
      {"partition", "_msl_partition", 0},
      {"resource", "_msl_resource", 0},
      {"uniform", "_msl_uniform", 0},
      {"shared", "_msl_shared", 0},
      {"layout", "_msl_layout", 0},
      {"buffer", "_msl_buffer", 0},
      {"coherent", "_msl_coherent", 0},
      {"readonly", "_msl_readonly", 0},
      {"writeonly", "_msl_writeonly", 0},
      {"precise", "_msl_precise", 0},
      {"invariant", "_msl_invariant", 0},
      {"in", "_msl_in", 0},
      {"out", "_msl_out", 0},
      {"inout", "_msl_inout", 0},
  };
  for (size_t i = 0; i < sizeof(table) / sizeof(table[0]); i++) {
    if (strlen(table[i].msl) == len && memcmp(tok, table[i].msl, len) == 0) {
      if (ext) {
        if (table[i].flag == 1) ext->uses_fp16 = true;
        else if (table[i].flag == 2) ext->uses_int16 = true;
        else if (table[i].flag == 3) ext->uses_int8 = true;
        else if (table[i].flag == 4) ext->uses_int64 = true;
        else if (table[i].flag == 5) ext->uses_subgroup = true;
      }
      return table[i].glsl;
    }
  }
  return NULL;
}

static void translate_type_str(const char *in, size_t in_len, char *out, size_t out_cap, ext_flags_t *ext) {
  strbuf_t sb;
  sb_init(&sb);
  size_t i = 0;
  while (i < in_len) {
    if (is_ident_start(in[i])) {
      size_t st = i;
      while (i < in_len && is_ident_char(in[i])) i++;
      size_t tl = i - st;
      if ((tl == 6 && memcmp(in + st, "device", 6) == 0) ||
          (tl == 8 && memcmp(in + st, "constant", 8) == 0) ||
          (tl == 5 && memcmp(in + st, "const", 5) == 0) ||
          (tl == 6 && memcmp(in + st, "thread", 6) == 0) ||
          (tl == 11 && memcmp(in + st, "threadgroup", 11) == 0) ||
          (tl == 6 && memcmp(in + st, "struct", 6) == 0)) {
        continue;
      }
      const char *mapped = map_msl_ident(in + st, tl, ext);
      if (sb.len > 0 && sb.data[sb.len - 1] != ' ') sb_append_c(&sb, ' ');
      if (mapped) sb_append(&sb, mapped);
      else sb_append_n(&sb, in + st, tl);
    } else {
      i++;
    }
  }
  if (sb.data && sb.len < out_cap) {
    memcpy(out, sb.data, sb.len + 1);
  } else if (out_cap > 0) {
    out[0] = '\0';
  }
  sb_free(&sb);
}

static bool is_integer_glsl_type(const char *t) {
  return strcmp(t, "int") == 0 || strcmp(t, "uint") == 0 ||
         strcmp(t, "int8_t") == 0 || strcmp(t, "uint8_t") == 0 ||
         strcmp(t, "int16_t") == 0 || strcmp(t, "uint16_t") == 0 ||
         strcmp(t, "int64_t") == 0 || strcmp(t, "uint64_t") == 0 ||
         strncmp(t, "ivec", 4) == 0 || strncmp(t, "uvec", 4) == 0 ||
         strncmp(t, "i16vec", 6) == 0 || strncmp(t, "u16vec", 6) == 0 ||
         strncmp(t, "i8vec", 5) == 0 || strncmp(t, "u8vec", 5) == 0 ||
         strcmp(t, "bool") == 0 || strncmp(t, "bvec", 4) == 0;
}

static void parse_struct_field_attr(const char *attr_raw, size_t attr_len, msl_struct_field_t *f) {
  char attr[128];
  trim_copy(attr_raw, attr_len, attr, sizeof(attr));
  if (strcmp(attr, "position") == 0) {
    f->is_position = true;
  } else if (strcmp(attr, "point_size") == 0) {
    f->is_point_size = true;
  } else if (strcmp(attr, "flat") == 0) {
    f->is_flat = true;
  } else if (strncmp(attr, "depth(", 6) == 0) {
    f->is_depth = true;
  } else if (strncmp(attr, "attribute(", 10) == 0) {
    unsigned long v = 0;
    if (parse_uint_in_parens(attr + 10, &v) && v < 31ul) {
      f->has_attr_idx = true;
      f->attr_idx = (uint32_t)v;
    }
  } else if (strncmp(attr, "color(", 6) == 0) {
    unsigned long v = 0;
    if (parse_uint_in_parens(attr + 6, &v) && v < 8ul) {
      f->has_color_idx = true;
      f->color_idx = (uint32_t)v;
    }
  } else if (strncmp(attr, "user(", 5) == 0) {
    const char *u = attr + 5;
    while (*u == ' ' || *u == '\t') u++;
    if (strncmp(u, "locn", 4) == 0) u += 4;
    else if (strncmp(u, "loc", 3) == 0) u += 3;
    unsigned long v = 0;
    if (parse_uint_in_parens(u, &v) && v < 32ul) {
      f->has_user_loc = true;
      f->user_loc = (uint32_t)v;
    }
  }
}

static bool parse_structs(const char *s,
                          size_t len,
                          msl_struct_t *out_structs,
                          size_t max_structs,
                          size_t *out_count,
                          char *err_buf,
                          size_t err_cap) {
  size_t count = 0;
  size_t i = 0;
  size_t brace_depth = 0;
  while (i < len && count < max_structs) {
    if (s[i] == '{') {
      if (++brace_depth > MSL_MAX_NESTING_DEPTH) {
        set_err(err_buf, err_cap, "block nesting depth exceeds limit (%u)",
                (unsigned)MSL_MAX_NESTING_DEPTH);
        return false;
      }
      i++;
      continue;
    }
    if (s[i] == '}') { if (brace_depth > 0) brace_depth--; i++; continue; }
    if (brace_depth == 0 && match_word_at(s, len, i, "struct")) {
      size_t p = i + 6;
      skip_ws_and_comments(s, len, &p);
      if (p >= len || !is_ident_start(s[p])) { i = p; continue; }
      size_t nstart = p;
      while (p < len && is_ident_char(s[p])) p++;
      size_t nlen = p - nstart;
      skip_ws_and_comments(s, len, &p);
      if (p >= len || s[p] != '{') { i = p; continue; }
      size_t bclose = 0;
      bool depth_exceeded = false;
      if (!find_matching_delim(s, len, p, '{', '}', &bclose, &depth_exceeded)) {
        if (depth_exceeded) {
          set_err(err_buf, err_cap, "struct nesting depth exceeds limit (%u)",
                  (unsigned)MSL_MAX_NESTING_DEPTH);
          return false;
        }
        i = p + 1;
        continue;
      }

      if (nlen > 0 && nlen < sizeof(out_structs[0].name)) {
        msl_struct_t *st = &out_structs[count];
        memset(st, 0, sizeof(*st));
        memcpy(st->name, s + nstart, nlen);
        st->name[nlen] = '\0';

        /* Parse semicolon-delimited fields inside { ... }. */
        size_t q = p + 1;
        while (q < bclose && st->num_fields < MSL_MAX_STRUCT_FIELDS) {
          size_t fstart = q;
          while (q < bclose && s[q] != ';') q++;
          size_t fend = q;
          if (q < bclose && s[q] == ';') q++;

          while (fstart < fend && isspace((unsigned char)s[fstart])) fstart++;
          while (fend > fstart && isspace((unsigned char)s[fend - 1])) fend--;
          if (fstart >= fend) continue;

          msl_struct_field_t field;
          memset(&field, 0, sizeof(field));

          /* Scan and record all [[...]] attributes on this field; track first attribute start. */
          size_t decl_end = fend;
          for (size_t k = fstart; k + 1 < fend; k++) {
            if (s[k] == '[' && s[k + 1] == '[') {
              if (decl_end == fend) decl_end = k;
              size_t m = k + 2;
              while (m + 1 < fend && !(s[m] == ']' && s[m + 1] == ']')) m++;
              if (m + 1 < fend) {
                parse_struct_field_attr(s + k + 2, m - (k + 2), &field);
                k = m + 1;
              }
            }
          }
          while (decl_end > fstart && isspace((unsigned char)s[decl_end - 1])) decl_end--;
          /* Parse trailing [N] array dimensions (if any) before extracting field name. */
          field.array_len = 1;
          size_t name_end = decl_end;
          while (name_end > fstart && s[name_end - 1] == ']') {
            size_t rbr = name_end - 1;
            size_t lbr = rbr;
            while (lbr > fstart && s[lbr] != '[') lbr--;
            if (s[lbr] != '[') {
              field.array_len = 0;
              break;
            }
            size_t ds = lbr + 1;
            size_t de = rbr;
            while (ds < de && isspace((unsigned char)s[ds])) ds++;
            while (de > ds && isspace((unsigned char)s[de - 1])) de--;
            if (ds >= de) {
              field.array_len = 0;
            } else {
              size_t dim = 0;
              bool dim_ok = true;
              for (size_t d = ds; d < de; d++) {
                if (!isdigit((unsigned char)s[d])) {
                  dim_ok = false;
                  break;
                }
                size_t digit = (size_t)(s[d] - '0');
                if (dim > (SIZE_MAX - digit) / 10u) {
                  dim_ok = false;
                  break;
                }
                dim = dim * 10u + digit;
              }
              if (!dim_ok || dim == 0 || (field.array_len > 0 && dim > SIZE_MAX / field.array_len)) {
                field.array_len = 0;
              } else {
                field.array_len *= dim;
              }
            }
            name_end = lbr;
            while (name_end > fstart && isspace((unsigned char)s[name_end - 1])) name_end--;
          }
          size_t name_start = name_end;
          while (name_start > fstart && is_ident_char(s[name_start - 1])) name_start--;
          size_t fnlen = name_end - name_start;
          if (fnlen == 0 || fnlen >= sizeof(field.name)) continue;
          memcpy(field.name, s + name_start, fnlen);
          field.name[fnlen] = '\0';

          translate_type_str(s + fstart, name_start - fstart, field.glsl_type, sizeof(field.glsl_type), NULL);
          if (field.glsl_type[0] == '\0') continue;

          st->fields[st->num_fields++] = field;
        }
        count++;
      }
      i = bclose + 1;
      continue;
    }
    i++;
  }
  *out_count = count;
  return true;
}

static const msl_struct_t *find_struct(const msl_struct_t *structs, size_t n_structs, const char *name) {
  for (size_t i = 0; i < n_structs; i++) {
    if (strcmp(structs[i].name, name) == 0) return &structs[i];
  }
  return NULL;
}

static bool find_functions(const char *s,
                           size_t len,
                           fn_span_t **out_spans,
                           size_t *out_count,
                           char *err_buf,
                           size_t err_cap) {
  *out_spans = NULL;
  *out_count = 0;
  size_t cap = 0;
  size_t count = 0;
  fn_span_t *arr = NULL;

  size_t i = 0;
  size_t brace_depth = 0;
  while (i < len) {
    if (s[i] == '{') {
      if (++brace_depth > MSL_MAX_NESTING_DEPTH) {
        set_err(err_buf, err_cap, "block nesting depth exceeds limit (%u)",
                (unsigned)MSL_MAX_NESTING_DEPTH);
        free(arr);
        return false;
      }
      i++;
      continue;
    }
    if (s[i] == '}') {
      if (brace_depth > 0) brace_depth--;
      i++;
      continue;
    }
    msl_stage_t stage = MSL_STAGE_UNKNOWN;
    size_t kw_len = 0;
    if (brace_depth == 0) {
      if (match_word_at(s, len, i, "kernel")) {
        stage = MSL_STAGE_COMPUTE;
        kw_len = 6;
      } else if (match_word_at(s, len, i, "vertex")) {
        stage = MSL_STAGE_VERTEX;
        kw_len = 6;
      } else if (match_word_at(s, len, i, "fragment")) {
        stage = MSL_STAGE_FRAGMENT;
        kw_len = 8;
      }
    }
    if (stage != MSL_STAGE_UNKNOWN) {
      size_t kstart = i;
      size_t p = i + kw_len;
      skip_ws_and_comments(s, len, &p);

      /* Parse return type up to function name + '('. */
      size_t ret_start = p;
      /* Find the opening '(' of the parameter list before any '{' or ';'. */
      size_t popen = p;
      size_t angle = 0;
      bool found_paren = false;
      while (popen < len) {
        if (s[popen] == '<') {
          if (++angle > MSL_MAX_NESTING_DEPTH) {
            set_err(err_buf, err_cap, "template nesting depth exceeds limit (%u)",
                    (unsigned)MSL_MAX_NESTING_DEPTH);
            free(arr);
            return false;
          }
        } else if (s[popen] == '>' && angle > 0) angle--;
        else if (angle == 0 && (s[popen] == '{' || s[popen] == ';')) break;
        else if (angle == 0 && s[popen] == '(') {
          /* Skip attributes like [[color(0)]] that contain parentheses. */
          bool in_attr = false;
          for (size_t back = popen; back > ret_start + 1; back--) {
            if (s[back - 1] == ']' && s[back - 2] == ']') break;
            if (s[back - 1] == '[' && s[back - 2] == '[') { in_attr = true; break; }
          }
          if (!in_attr) {
            found_paren = true;
            break;
          }
        }
        popen++;
      }
      if (!found_paren) {
        i += kw_len;
        continue;
      }

      /* Extract function name immediately preceding '('. */
      size_t nend = popen;
      while (nend > ret_start && isspace((unsigned char)s[nend - 1])) nend--;
      size_t nstart = nend;
      while (nstart > ret_start && is_ident_char(s[nstart - 1])) nstart--;
      size_t nlen = nend - nstart;
      if (nlen == 0 || !is_ident_start(s[nstart]) || nstart == ret_start) {
        i += kw_len;
        continue;
      }

      /* Validate compute kernels return void. */
      char ret_raw[128];
      trim_copy(s + ret_start, nstart - ret_start, ret_raw, sizeof(ret_raw));
      if (stage == MSL_STAGE_COMPUTE && strcmp(ret_raw, "void") != 0) {
        i += kw_len;
        continue;
      }

      size_t pclose = 0;
      bool depth_exceeded = false;
      if (!find_matching_delim(s, len, popen, '(', ')', &pclose, &depth_exceeded)) {
        if (depth_exceeded) {
          set_err(err_buf, err_cap, "parameter list nesting depth exceeds limit (%u)",
                  (unsigned)MSL_MAX_NESTING_DEPTH);
          free(arr);
          return false;
        }
        i = popen + 1;
        continue;
      }
      size_t after_p = pclose + 1;
      skip_ws_and_comments(s, len, &after_p);

      /* Optional trailing return attribute between ')' and '{', e.g. [[color(0)]]. */
      char ret_attr[128] = {0};
      if (after_p + 1 < len && s[after_p] == '[' && s[after_p + 1] == '[') {
        size_t aend = after_p + 2;
        while (aend + 1 < len && !(s[aend] == ']' && s[aend + 1] == ']')) aend++;
        if (aend + 1 < len) {
          trim_copy(s + after_p + 2, aend - (after_p + 2), ret_attr, sizeof(ret_attr));
          after_p = aend + 2;
          skip_ws_and_comments(s, len, &after_p);
        }
      }

      size_t bopen = after_p;
      if (bopen >= len || s[bopen] != '{') {
        i = bopen;
        continue;
      }
      size_t bclose = 0;
      if (!find_matching_delim(s, len, bopen, '{', '}', &bclose, &depth_exceeded)) {
        if (depth_exceeded) {
          set_err(err_buf, err_cap, "function body nesting depth exceeds limit (%u)",
                  (unsigned)MSL_MAX_NESTING_DEPTH);
          free(arr);
          return false;
        }
        i = bopen + 1;
        continue;
      }
      if (nlen > 0 && nlen < sizeof(arr[0].name)) {
        if (count == cap) {
          size_t ncap = cap ? cap * 2 : 16;
          if (ncap > 4096) {
            set_err(err_buf, err_cap, "too many MSL shader functions");
            free(arr);
            return false;
          }
          fn_span_t *narr = realloc(arr, ncap * sizeof(*narr));
          if (!narr) {
            set_err(err_buf, err_cap, "out of memory scanning MSL functions");
            free(arr);
            return false;
          }
          arr = narr;
          cap = ncap;
        }
        memset(&arr[count], 0, sizeof(arr[count]));
        memcpy(arr[count].name, s + nstart, nlen);
        arr[count].name[nlen] = '\0';
        arr[count].stage = stage;
        snprintf(arr[count].ret_type_raw, sizeof(arr[count].ret_type_raw), "%s", ret_raw);
        snprintf(arr[count].ret_attr, sizeof(arr[count].ret_attr), "%s", ret_attr);
        arr[count].start = kstart;
        arr[count].params_open = popen;
        arr[count].params_close = pclose;
        arr[count].body_open = bopen;
        arr[count].body_close = bclose;
        count++;
      }
      i = bclose + 1;
      continue;
    }
    i++;
  }
  *out_spans = arr;
  *out_count = count;
  return true;
}

AIR2_MSL_HIDDEN size_t air2_msl_extract_function_names(const char *src,
                                                       size_t src_len,
                                                       bool include_graphics,
                                                       char *out_buf,
                                                       size_t out_cap) {
  if (!src || src_len == 0) return 0;
  if (out_buf && out_cap == 0) return 0;
  strbuf_t clean;
  if (!strip_comments(src, src_len, &clean)) {
    sb_free(&clean);
    return 0;
  }
  fn_span_t *spans = NULL;
  size_t n = 0;
  if (!find_functions(clean.data, clean.len, &spans, &n, NULL, 0)) {
    sb_free(&clean);
    return 0;
  }
  size_t pos = 0;
  for (size_t i = 0; i < n; i++) {
    if (!include_graphics && spans[i].stage != MSL_STAGE_COMPUTE) continue;
    size_t nl = strlen(spans[i].name);
    if (out_buf) {
      if (nl + 1 > out_cap - pos) break;
      memcpy(out_buf + pos, spans[i].name, nl + 1);
    }
    pos += nl + 1;
  }
  free(spans);
  sb_free(&clean);
  return pos;
}

AIR2_MSL_HIDDEN size_t air2_msl_extract_kernel_names(const char *src,
                                                     size_t src_len,
                                                     char *out_buf,
                                                     size_t out_cap) {
  return air2_msl_extract_function_names(src, src_len, false, out_buf, out_cap);
}

AIR2_MSL_HIDDEN bool air2_msl_list_functions(const char *src,
                                             size_t src_len,
                                             bool include_graphics,
                                             msl_func_info_t **out_funcs,
                                             size_t *out_count) {
  if (!out_funcs || !out_count) return false;
  *out_funcs = NULL;
  *out_count = 0;
  if (!src || src_len == 0) return false;
  strbuf_t clean;
  if (!strip_comments(src, src_len, &clean)) {
    sb_free(&clean);
    return false;
  }
  fn_span_t *spans = NULL;
  size_t n = 0;
  if (!find_functions(clean.data, clean.len, &spans, &n, NULL, 0)) {
    sb_free(&clean);
    return false;
  }
  size_t keep = 0;
  for (size_t i = 0; i < n; i++) {
    if (!include_graphics && spans[i].stage != MSL_STAGE_COMPUTE) continue;
    keep++;
  }
  if (keep > 0) {
    msl_func_info_t *list = calloc(keep, sizeof(*list));
    if (!list) {
      free(spans);
      sb_free(&clean);
      return false;
    }
    size_t idx = 0;
    for (size_t i = 0; i < n; i++) {
      if (!include_graphics && spans[i].stage != MSL_STAGE_COMPUTE) continue;
      snprintf(list[idx].name, sizeof(list[idx].name), "%s", spans[i].name);
      list[idx].stage = spans[i].stage;
      idx++;
    }
    *out_funcs = list;
    *out_count = keep;
  }
  free(spans);
  sb_free(&clean);
  return true;
}

AIR2_MSL_HIDDEN void air2_msl_free(void *ptr) {
  free(ptr);
}

/* Split top-level comma-separated argument ranges inside s[start..end]. */
static size_t split_call_args(const char *s, size_t start, size_t end, size_t *arg_s, size_t *arg_e, size_t max_args) {
  size_t count = 0;
  size_t cur = start;
  size_t depth = 0;
  for (size_t q = start; q <= end; q++) {
    if (q < end) {
      if (s[q] == '(' || s[q] == '[' || s[q] == '{' || s[q] == '<') depth++;
      else if (s[q] == ')' || s[q] == ']' || s[q] == '}' || s[q] == '>') {
        if (depth > 0) depth--;
      }
    }
    if (q == end || (s[q] == ',' && depth == 0)) {
      size_t a = cur;
      size_t b = q;
      while (a < b && isspace((unsigned char)s[a])) a++;
      while (b > a && isspace((unsigned char)s[b - 1])) b--;
      if (a < b && count < max_args) {
        arg_s[count] = a;
        arg_e[count] = b;
        count++;
      }
      cur = q + 1;
    }
  }
  return count;
}

static const tex_binding_t *find_tex_binding(const tex_binding_t *texs, size_t num_texs, const char *tok, size_t len) {
  for (size_t i = 0; i < num_texs; i++) {
    if (strlen(texs[i].msl_name) == len && memcmp(texs[i].msl_name, tok, len) == 0) {
      return &texs[i];
    }
  }
  return NULL;
}

typedef struct {
  const ident_remap_t *remaps;
  size_t num_remaps;
  const tex_binding_t *texs;
  size_t num_texs;
  ext_flags_t *ext;
  char *err_buf;
  size_t err_cap;
} rewrite_ctx_t;

static bool rewrite_code_tokens(const char *s,
                                size_t len,
                                const rewrite_ctx_t *ctx,
                                size_t depth,
                                strbuf_t *out) {
  if (depth > MSL_MAX_RECURSION_DEPTH) {
    set_err(ctx->err_buf, ctx->err_cap, "MSL expression recursion depth exceeds limit (%u)",
            (unsigned)MSL_MAX_RECURSION_DEPTH);
    return false;
  }
  if (!s && len > 0) {
    set_err(ctx->err_buf, ctx->err_cap, "null MSL token slice");
    return false;
  }
  if (out->oom) return false;

  size_t i = 0;
  char prev_nonws = '\0';
  while (i < len) {
    if (out->oom) return false;
    if (i + 7 <= len && memcmp(s + i, "metal::", 7) == 0 &&
        (i == 0 || !is_ident_char(s[i - 1]))) {
      i += 7;
      continue;
    }
    if (s[i] == '(') {
      size_t p = i + 1;
      skip_ws_and_comments(s, len, &p);
      if (match_word_at(s, len, p, "void")) {
        p += 4;
        skip_ws_and_comments(s, len, &p);
        if (p < len && s[p] == ')') {
          p++;
          skip_ws_and_comments(s, len, &p);
          if (p < len && is_ident_start(s[p])) {
            while (p < len && is_ident_char(s[p])) p++;
            skip_ws_and_comments(s, len, &p);
            if (p < len && s[p] == ';') {
              i = p + 1;
              continue;
            }
          }
        }
      }
    }
    if (match_word_at(s, len, i, "discard_fragment")) {
      size_t p = i + 16;
      skip_ws_and_comments(s, len, &p);
      size_t close_p = 0;
      bool depth_exceeded = false;
      if (p < len && s[p] == '(') {
        if (find_matching_delim(s, len, p, '(', ')', &close_p, &depth_exceeded)) {
          sb_append(out, "discard");
          i = close_p + 1;
          prev_nonws = 'x';
          continue;
        }
        if (depth_exceeded) {
          set_err(ctx->err_buf, ctx->err_cap, "expression nesting depth exceeds limit (%u)",
                  (unsigned)MSL_MAX_NESTING_DEPTH);
          return false;
        }
      }
    }
    if (match_word_at(s, len, i, "saturate")) {
      size_t p = i + 8;
      skip_ws_and_comments(s, len, &p);
      size_t close_p = 0;
      bool depth_exceeded = false;
      if (p < len && s[p] == '(') {
        if (find_matching_delim(s, len, p, '(', ')', &close_p, &depth_exceeded)) {
          sb_append(out, "clamp((");
          if (!rewrite_code_tokens(s + p + 1, close_p - p - 1, ctx, depth + 1, out)) return false;
          sb_append(out, "), 0.0, 1.0)");
          i = close_p + 1;
          prev_nonws = ')';
          continue;
        }
        if (depth_exceeded) {
          set_err(ctx->err_buf, ctx->err_cap, "expression nesting depth exceeds limit (%u)",
                  (unsigned)MSL_MAX_NESTING_DEPTH);
          return false;
        }
      }
    }
    if (match_word_at(s, len, i, "threadgroup_barrier")) {
      size_t p = i + 19;
      skip_ws_and_comments(s, len, &p);
      size_t close_p = 0;
      bool depth_exceeded = false;
      if (p < len && s[p] == '(') {
        if (find_matching_delim(s, len, p, '(', ')', &close_p, &depth_exceeded)) {
          sb_append(out, "barrier()");
          i = close_p + 1;
          prev_nonws = ')';
          continue;
        }
        if (depth_exceeded) {
          set_err(ctx->err_buf, ctx->err_cap, "expression nesting depth exceeds limit (%u)",
                  (unsigned)MSL_MAX_NESTING_DEPTH);
          return false;
        }
      }
    }
    if (match_word_at(s, len, i, "simd_vote") && i + 9 + 8 <= len &&
        memcmp(s + i + 9, "::vote_t", 8) == 0) {
      size_t p = i + 17;
      skip_ws_and_comments(s, len, &p);
      size_t close_p = 0;
      bool depth_exceeded = false;
      if (p < len && s[p] == '(') {
        if (find_matching_delim(s, len, p, '(', ')', &close_p, &depth_exceeded)) {
          if (ctx->ext) ctx->ext->uses_subgroup = true;
          sb_append(out, "((");
          if (!rewrite_code_tokens(s + p + 1, close_p - p - 1, ctx, depth + 1, out)) return false;
          sb_append(out, ").x)");
          i = close_p + 1;
          prev_nonws = ')';
          continue;
        }
        if (depth_exceeded) {
          set_err(ctx->err_buf, ctx->err_cap, "expression nesting depth exceeds limit (%u)",
                  (unsigned)MSL_MAX_NESTING_DEPTH);
          return false;
        }
      }
    }
    {
      static const struct {
        const char *msl;
        size_t mlen;
        const char *glsl;
      } atom_ops[] = {
          {"atomic_fetch_add_explicit", 25, "atomicAdd"},
          {"atomic_fetch_sub_explicit", 25, "atomicAdd"},
          {"atomic_fetch_min_explicit", 25, "atomicMin"},
          {"atomic_fetch_max_explicit", 25, "atomicMax"},
          {"atomic_fetch_and_explicit", 25, "atomicAnd"},
          {"atomic_fetch_or_explicit", 24, "atomicOr"},
          {"atomic_fetch_xor_explicit", 25, "atomicXor"},
          {"atomic_exchange_explicit", 24, "atomicExchange"},
      };
      bool matched_atom = false;
      for (size_t ao = 0; ao < sizeof(atom_ops) / sizeof(atom_ops[0]); ao++) {
        if (match_word_at(s, len, i, atom_ops[ao].msl)) {
          size_t p = i + atom_ops[ao].mlen;
          skip_ws_and_comments(s, len, &p);
          size_t close_p = 0;
          bool depth_exceeded = false;
          if (p < len && s[p] == '(') {
            if (!find_matching_delim(s, len, p, '(', ')', &close_p, &depth_exceeded)) {
              if (depth_exceeded) {
                set_err(ctx->err_buf, ctx->err_cap, "expression nesting depth exceeds limit (%u)",
                        (unsigned)MSL_MAX_NESTING_DEPTH);
                return false;
              }
              continue;
            }
            size_t c1 = 0, c2 = 0;
            size_t arg_depth = 0;
            for (size_t q = p + 1; q < close_p; q++) {
              if (s[q] == '(' || s[q] == '[' || s[q] == '{') arg_depth++;
              else if (s[q] == ')' || s[q] == ']' || s[q] == '}') {
                if (arg_depth > 0) arg_depth--;
              } else if (s[q] == ',' && arg_depth == 0) {
                if (!c1) c1 = q;
                else if (!c2) {
                  c2 = q;
                  break;
                }
              }
            }
            if (c1 > p + 1) {
              size_t a0_s = p + 1, a0_e = c1;
              while (a0_s < a0_e && isspace((unsigned char)s[a0_s])) a0_s++;
              while (a0_e > a0_s && isspace((unsigned char)s[a0_e - 1])) a0_e--;
              bool had_amp = false;
              if (a0_s < a0_e && s[a0_s] == '&') {
                had_amp = true;
                a0_s++;
                while (a0_s < a0_e && isspace((unsigned char)s[a0_s])) a0_s++;
              }
              size_t a1_s = c1 + 1, a1_e = c2 ? c2 : close_p;
              while (a1_s < a1_e && isspace((unsigned char)s[a1_s])) a1_s++;
              while (a1_e > a1_s && isspace((unsigned char)s[a1_e - 1])) a1_e--;
              sb_append(out, atom_ops[ao].glsl);
              sb_append_c(out, '(');
              if (!rewrite_code_tokens(s + a0_s, a0_e - a0_s, ctx, depth + 1, out)) return false;
              if (!had_amp && memchr(s + a0_s, '[', a0_e - a0_s) == NULL) sb_append(out, "[0]");
              sb_append(out, ", ");
              if (ao == 1) sb_append(out, "-(");
              if (!rewrite_code_tokens(s + a1_s, a1_e - a1_s, ctx, depth + 1, out)) return false;
              if (ao == 1) sb_append_c(out, ')');
              sb_append_c(out, ')');
              i = close_p + 1;
              prev_nonws = ')';
              matched_atom = true;
              break;
            }
          }
        }
      }
      if (matched_atom) continue;
    }
    if (match_word_at(s, len, i, "static_cast")) {
      size_t p = i + 11;
      skip_ws_and_comments(s, len, &p);
      size_t close_a = 0;
      bool depth_exceeded = false;
      if (p < len && s[p] == '<') {
        if (find_matching_delim(s, len, p, '<', '>', &close_a, &depth_exceeded)) {
          char tbuf[128];
          translate_type_str(s + p + 1, close_a - p - 1, tbuf, sizeof(tbuf), ctx->ext);
          sb_append(out, tbuf);
          i = close_a + 1;
          prev_nonws = 'x';
          continue;
        }
        if (depth_exceeded) {
          set_err(ctx->err_buf, ctx->err_cap, "template nesting depth exceeds limit (%u)",
                  (unsigned)MSL_MAX_NESTING_DEPTH);
          return false;
        }
      }
    }
    if (match_word_at(s, len, i, "thread") && prev_nonws != '.') {
      i += 6;
      continue;
    }
    if ((s[i] >= '0' && s[i] <= '9') && (i == 0 || !is_ident_char(s[i - 1]))) {
      size_t st = i;
      bool has_dot_or_exp = false;
      if (s[i] == '0' && i + 1 < len && (s[i + 1] == 'x' || s[i + 1] == 'X')) {
        i += 2;
        while (i < len && isxdigit((unsigned char)s[i])) i++;
      } else {
        while (i < len && (isdigit((unsigned char)s[i]) || s[i] == '.')) {
          if (s[i] == '.') has_dot_or_exp = true;
          i++;
        }
        if (i < len && (s[i] == 'e' || s[i] == 'E')) {
          has_dot_or_exp = true;
          i++;
          if (i < len && (s[i] == '+' || s[i] == '-')) i++;
          while (i < len && isdigit((unsigned char)s[i])) i++;
        }
      }
      if (has_dot_or_exp && i < len && (s[i] == 'h' || s[i] == 'H') &&
          (i + 1 >= len || !is_ident_char(s[i + 1]))) {
        if (ctx->ext) ctx->ext->uses_fp16 = true;
        sb_append(out, "float16_t(");
        sb_append_n(out, s + st, i - st);
        sb_append_c(out, ')');
        i++;
        prev_nonws = ')';
        continue;
      }
      while (i < len && is_ident_char(s[i])) i++;
      sb_append_n(out, s + st, i - st);
      prev_nonws = s[i - 1];
      continue;
    }
    if (is_ident_start(s[i])) {
      size_t st = i;
      while (i < len && is_ident_char(s[i])) i++;
      size_t tl = i - st;

      /* Intercept MSL texture method calls: tex.sample(...), tex.read(...), tex.write(...), tex.get_width(). */
      if (prev_nonws != '.' && ctx->num_texs > 0) {
        const tex_binding_t *tb = find_tex_binding(ctx->texs, ctx->num_texs, s + st, tl);
        if (tb) {
          size_t p = i;
          skip_ws_and_comments(s, len, &p);
          if (p < len && s[p] == '.') {
            p++;
            skip_ws_and_comments(s, len, &p);
            size_t mstart = p;
            while (p < len && is_ident_char(s[p])) p++;
            size_t mlen = p - mstart;
            skip_ws_and_comments(s, len, &p);
            size_t close_p = 0;
            bool depth_exceeded = false;
            if (p < len && s[p] == '(') {
              if (!find_matching_delim(s, len, p, '(', ')', &close_p, &depth_exceeded)) {
                if (depth_exceeded) {
                  set_err(ctx->err_buf, ctx->err_cap, "expression nesting depth exceeds limit (%u)",
                          (unsigned)MSL_MAX_NESTING_DEPTH);
                  return false;
                }
              } else {
                size_t as[6], ae[6];
                size_t nargs = split_call_args(s, p + 1, close_p, as, ae, 6);
                if (mlen == 6 && memcmp(s + mstart, "sample", 6) == 0 && nargs >= 2) {
                  /* tex.sample(samp, uv) or tex.sample(samp, uv, level(lod)) / bias(b) */
                  bool is_lod = false;
                  bool is_bias = false;
                  size_t extra_s = 0, extra_e = 0;
                  if (nargs >= 3) {
                    if (match_word_at(s, ae[2], as[2], "level")) {
                      size_t lp = as[2] + 5;
                      skip_ws_and_comments(s, ae[2], &lp);
                      size_t lc = 0;
                      bool sub_exceeded = false;
                      if (lp < ae[2] && s[lp] == '(') {
                        if (find_matching_delim(s, ae[2], lp, '(', ')', &lc, &sub_exceeded)) {
                          is_lod = true;
                          extra_s = lp + 1;
                          extra_e = lc;
                        } else if (sub_exceeded) {
                          set_err(ctx->err_buf, ctx->err_cap, "expression nesting depth exceeds limit (%u)",
                                  (unsigned)MSL_MAX_NESTING_DEPTH);
                          return false;
                        }
                      }
                    } else if (match_word_at(s, ae[2], as[2], "bias")) {
                      size_t bp = as[2] + 4;
                      skip_ws_and_comments(s, ae[2], &bp);
                      size_t bc = 0;
                      bool sub_exceeded = false;
                      if (bp < ae[2] && s[bp] == '(') {
                        if (find_matching_delim(s, ae[2], bp, '(', ')', &bc, &sub_exceeded)) {
                          is_bias = true;
                          extra_s = bp + 1;
                          extra_e = bc;
                        } else if (sub_exceeded) {
                          set_err(ctx->err_buf, ctx->err_cap, "expression nesting depth exceeds limit (%u)",
                                  (unsigned)MSL_MAX_NESTING_DEPTH);
                          return false;
                        }
                      }
                    }
                  }
                  if (tb->is_depth) sb_append_c(out, '(');
                  sb_append(out, is_lod ? "textureLod(" : "texture(");
                  sb_append(out, tb->sampler_ctor);
                  sb_append_c(out, '(');
                  sb_append(out, tb->glsl_name);
                  sb_append(out, ", ");
                  if (!rewrite_code_tokens(s + as[0], ae[0] - as[0], ctx, depth + 1, out)) return false;
                  sb_append(out, "), ");
                  if (!rewrite_code_tokens(s + as[1], ae[1] - as[1], ctx, depth + 1, out)) return false;
                  if (is_lod || is_bias) {
                    sb_append(out, ", ");
                    if (!rewrite_code_tokens(s + extra_s, extra_e - extra_s, ctx, depth + 1, out)) return false;
                  }
                  sb_append_c(out, ')');
                  if (tb->is_depth) sb_append(out, ".x)");
                  i = close_p + 1;
                  prev_nonws = ')';
                  continue;
                } else if (mlen == 14 && memcmp(s + mstart, "sample_compare", 14) == 0 && nargs >= 3) {
                  sb_append(out, "texture(");
                  sb_append(out, tb->shadow_ctor);
                  sb_append_c(out, '(');
                  sb_append(out, tb->glsl_name);
                  sb_append(out, ", ");
                  if (!rewrite_code_tokens(s + as[0], ae[0] - as[0], ctx, depth + 1, out)) return false;
                  sb_append(out, "), vec3(");
                  if (!rewrite_code_tokens(s + as[1], ae[1] - as[1], ctx, depth + 1, out)) return false;
                  sb_append(out, ", ");
                  if (!rewrite_code_tokens(s + as[2], ae[2] - as[2], ctx, depth + 1, out)) return false;
                  sb_append(out, "))");
                  i = close_p + 1;
                  prev_nonws = ')';
                  continue;
                } else if (mlen == 4 && memcmp(s + mstart, "read", 4) == 0 && nargs >= 1) {
                  if (tb->is_storage) {
                    sb_printf(out, "imageLoad(%s, %s(", tb->glsl_name, tb->coord_ivec);
                    if (!rewrite_code_tokens(s + as[0], ae[0] - as[0], ctx, depth + 1, out)) return false;
                    sb_append(out, "))");
                  } else {
                    if (ctx->ext) ctx->ext->uses_samplerless_tex = true;
                    if (tb->is_depth) sb_append_c(out, '(');
                    sb_printf(out, "texelFetch(%s, %s(", tb->glsl_name, tb->coord_ivec);
                    if (!rewrite_code_tokens(s + as[0], ae[0] - as[0], ctx, depth + 1, out)) return false;
                    sb_append(out, "), ");
                    if (nargs >= 2) {
                      sb_append(out, "int(");
                      if (!rewrite_code_tokens(s + as[1], ae[1] - as[1], ctx, depth + 1, out)) return false;
                      sb_append_c(out, ')');
                    } else {
                      sb_append_c(out, '0');
                    }
                    sb_append_c(out, ')');
                    if (tb->is_depth) sb_append(out, ".x)");
                  }
                  i = close_p + 1;
                  prev_nonws = ')';
                  continue;
                } else if (mlen == 5 && memcmp(s + mstart, "write", 5) == 0 && nargs >= 2) {
                  sb_printf(out, "imageStore(%s, %s(", tb->glsl_name, tb->coord_ivec);
                  if (!rewrite_code_tokens(s + as[1], ae[1] - as[1], ctx, depth + 1, out)) return false;
                  sb_append(out, "), ");
                  if (!rewrite_code_tokens(s + as[0], ae[0] - as[0], ctx, depth + 1, out)) return false;
                  sb_append_c(out, ')');
                  i = close_p + 1;
                  prev_nonws = ')';
                  continue;
                } else if ((mlen == 9 && memcmp(s + mstart, "get_width", 9) == 0) ||
                           (mlen == 10 && memcmp(s + mstart, "get_height", 10) == 0) ||
                           (mlen == 9 && memcmp(s + mstart, "get_depth", 9) == 0)) {
                  const char *comp = (mlen == 9 && s[mstart + 4] == 'w') ? ".x"
                                     : (mlen == 10)                      ? ".y"
                                                                         : ".z";
                  if (tb->is_storage) {
                    sb_printf(out, "uint(imageSize(%s)%s)", tb->glsl_name, comp);
                  } else {
                    if (ctx->ext) ctx->ext->uses_samplerless_tex = true;
                    sb_printf(out, "uint(textureSize(%s, ", tb->glsl_name);
                    if (nargs >= 1) {
                      sb_append(out, "int(");
                      if (!rewrite_code_tokens(s + as[0], ae[0] - as[0], ctx, depth + 1, out)) return false;
                      sb_append_c(out, ')');
                    } else {
                      sb_append_c(out, '0');
                    }
                    sb_printf(out, ")%s)", comp);
                  }
                  i = close_p + 1;
                  prev_nonws = ')';
                  continue;
                }
              }
            }
          }
        }
      }

      if (prev_nonws != '.') {
        bool replaced = false;
        for (size_t r = 0; r < ctx->num_remaps; r++) {
          if (strlen(ctx->remaps[r].from) == tl && memcmp(s + st, ctx->remaps[r].from, tl) == 0) {
            sb_append(out, ctx->remaps[r].to);
            replaced = true;
            break;
          }
        }
        if (!replaced) {
          const char *mapped = map_msl_ident(s + st, tl, ctx->ext);
          if (mapped) sb_append(out, mapped);
          else sb_append_n(out, s + st, tl);
        }
      } else {
        sb_append_n(out, s + st, tl);
      }
      prev_nonws = 'x';
      continue;
    }
    char c = s[i++];
    sb_append_c(out, c);
    if (!isspace((unsigned char)c)) prev_nonws = c;
  }
  return !out->oom;
}

static const char *default_zero_for_type(const char *t) {
  if (strcmp(t, "bool") == 0) return "false";
  if (strcmp(t, "float") == 0) return "0.0";
  if (strcmp(t, "float16_t") == 0) return "float16_t(0.0)";
  if (strcmp(t, "uint") == 0) return "0u";
  return "0";
}

/* Strip [[...]] attributes from a top-level struct body line before token rewriting. */
static bool rewrite_top_level_line(const char *s,
                                   size_t len,
                                   ext_flags_t *ext,
                                   strbuf_t *out,
                                   char *err_buf,
                                   size_t err_cap) {
  rewrite_ctx_t ctx = {NULL, 0, NULL, 0, ext, err_buf, err_cap};
  size_t i = 0;
  size_t seg = 0;
  while (i + 1 < len) {
    if (s[i] == '[' && s[i + 1] == '[') {
      if (i > seg) {
        if (!rewrite_code_tokens(s + seg, i - seg, &ctx, 0, out)) return false;
      }
      size_t m = i + 2;
      while (m + 1 < len && !(s[m] == ']' && s[m + 1] == ']')) m++;
      i = (m + 1 < len) ? (m + 2) : len;
      seg = i;
      continue;
    }
    i++;
  }
  if (len > seg) {
    if (!rewrite_code_tokens(s + seg, len - seg, &ctx, 0, out)) return false;
  }
  return !out->oom;
}

static bool translate_top_level(const char *s,
                                size_t len,
                                uint32_t ls_base,
                                ext_flags_t *ext,
                                strbuf_t *out,
                                char *err_buf,
                                size_t err_cap) {
  size_t i = 0;
  while (i < len) {
    if (s[i] == '#') {
      size_t ls = i;
      while (i < len && s[i] != '\n') i++;
      if (i < len) i++;
      sb_append_n(out, s + ls, i - ls);
      continue;
    }
    if (match_word_at(s, len, i, "using")) {
      size_t p = i + 5;
      while (p < len && s[p] != ';') p++;
      if (p < len) p++;
      i = p;
      continue;
    }
    if (match_word_at(s, len, i, "constant")) {
      size_t semi = i;
      while (semi < len && s[semi] != ';' && s[semi] != '{') semi++;
      if (semi < len && s[semi] == ';') {
        const char *fc = find_substr_n(s + i, semi - i, "function_constant");
        if (fc) {
          const char *lpar = memchr(fc, '(', (size_t)((s + semi) - fc));
          unsigned long cid = 0;
          if (!lpar ||
              !parse_uint_in_parens_n(lpar + 1, (size_t)((s + semi) - (lpar + 1)), &cid)) {
            set_err(err_buf, err_cap, "malformed [[function_constant(...)]] index");
            return false;
          }
          if (cid > AIR2_MAX_FC_SPEC_ID ||
              (cid >= (unsigned long)ls_base && cid <= (unsigned long)ls_base + 2ul)) {
            set_err(err_buf, err_cap, "function_constant index %lu out of allowed range", cid);
            return false;
          }
          const char *br = find_substr_n(s + i, semi - i, "[[");
          if (!br || br < s + i + 8) {
            set_err(err_buf, err_cap, "malformed function_constant declaration");
            return false;
          }
          const char *p = s + i + 8;
          while (p < br && isspace((unsigned char)*p)) p++;
          const char *end = br;
          while (end > p && isspace((unsigned char)end[-1])) end--;
          const char *name_s = end;
          while (name_s > p && is_ident_char(name_s[-1])) name_s--;
          char name[64] = {0};
          size_t nl = (size_t)(end - name_s);
          if (nl == 0 || nl >= sizeof(name)) {
            set_err(err_buf, err_cap, "invalid function_constant name");
            return false;
          }
          memcpy(name, name_s, nl);
          const char *esc_name = map_msl_ident(name, nl, NULL);
          char tbuf[64] = {0};
          translate_type_str(p, (size_t)(name_s - p), tbuf, sizeof(tbuf), ext);
          if (tbuf[0] == '\0') {
            set_err(err_buf, err_cap, "invalid function_constant type");
            return false;
          }
          sb_printf(out, "layout(constant_id = %lu) const %s %s = %s;\n",
                    cid, tbuf, esc_name ? esc_name : name, default_zero_for_type(tbuf));
          i = semi + 1;
          continue;
        }
        sb_append(out, "const");
        i += 8;
        continue;
      }
    }
    size_t st = i;
    while (i < len && s[i] != '\n') i++;
    if (i < len) i++;
    if (!rewrite_top_level_line(s + st, i - st, ext, out, err_buf, err_cap)) {
      return false;
    }
  }
  return !out->oom;
}

static bool glsl_type_layout_impl(const char *t,
                                  const msl_struct_t *structs,
                                  size_t n_structs,
                                  size_t depth,
                                  size_t *visits_left,
                                  size_t *out_size,
                                  size_t *out_align) {
  if (!t || !t[0]) { *out_size = 16; *out_align = 16; return true; }
  if (strcmp(t, "int8_t") == 0 || strcmp(t, "uint8_t") == 0) {
    *out_size = 1; *out_align = 1; return true;
  }
  if (strcmp(t, "float16_t") == 0 || strcmp(t, "int16_t") == 0 || strcmp(t, "uint16_t") == 0 ||
      strcmp(t, "i8vec2") == 0 || strcmp(t, "u8vec2") == 0) {
    *out_size = 2; *out_align = 2; return true;
  }
  if (strcmp(t, "float") == 0 || strcmp(t, "int") == 0 || strcmp(t, "uint") == 0 ||
      strcmp(t, "bool") == 0 ||
      strcmp(t, "i8vec3") == 0 || strcmp(t, "u8vec3") == 0 ||
      strcmp(t, "i8vec4") == 0 || strcmp(t, "u8vec4") == 0 ||
      strcmp(t, "f16vec2") == 0 || strcmp(t, "i16vec2") == 0 || strcmp(t, "u16vec2") == 0) {
    *out_size = 4; *out_align = 4; return true;
  }
  if (strcmp(t, "double") == 0 || strcmp(t, "int64_t") == 0 || strcmp(t, "uint64_t") == 0 ||
      strcmp(t, "f16vec3") == 0 || strcmp(t, "f16vec4") == 0 ||
      strcmp(t, "i16vec3") == 0 || strcmp(t, "i16vec4") == 0 ||
      strcmp(t, "u16vec3") == 0 || strcmp(t, "u16vec4") == 0 ||
      strcmp(t, "vec2") == 0 || strcmp(t, "ivec2") == 0 ||
      strcmp(t, "uvec2") == 0 || strcmp(t, "bvec2") == 0) {
    *out_size = 8; *out_align = 8; return true;
  }
  if (strcmp(t, "vec3") == 0 || strcmp(t, "vec4") == 0 ||
      strcmp(t, "ivec3") == 0 || strcmp(t, "ivec4") == 0 ||
      strcmp(t, "uvec3") == 0 || strcmp(t, "uvec4") == 0 ||
      strcmp(t, "bvec3") == 0 || strcmp(t, "bvec4") == 0 ||
      strcmp(t, "dvec2") == 0) {
    *out_size = 16; *out_align = 16; return true;
  }
  if (strcmp(t, "dvec3") == 0 || strcmp(t, "dvec4") == 0) {
    *out_size = 32; *out_align = 32; return true;
  }
  if (strcmp(t, "f16mat2") == 0 || strcmp(t, "f16mat2x2") == 0) {
    *out_size = 8; *out_align = 4; return true;
  }
  if (strcmp(t, "f16mat3x2") == 0) {
    *out_size = 12; *out_align = 4; return true;
  }
  if (strcmp(t, "f16mat4x2") == 0) {
    *out_size = 16; *out_align = 4; return true;
  }
  if (strcmp(t, "f16mat2x3") == 0 || strcmp(t, "f16mat2x4") == 0) {
    *out_size = 16; *out_align = 8; return true;
  }
  if (strcmp(t, "f16mat3") == 0 || strcmp(t, "f16mat3x3") == 0 || strcmp(t, "f16mat3x4") == 0) {
    *out_size = 24; *out_align = 8; return true;
  }
  if (strcmp(t, "f16mat4x3") == 0 || strcmp(t, "f16mat4") == 0 || strcmp(t, "f16mat4x4") == 0) {
    *out_size = 32; *out_align = 8; return true;
  }
  if (strcmp(t, "mat2") == 0 || strcmp(t, "mat2x2") == 0) {
    *out_size = 16; *out_align = 8; return true;
  }
  if (strcmp(t, "mat3x2") == 0) {
    *out_size = 24; *out_align = 8; return true;
  }
  if (strcmp(t, "mat4x2") == 0) {
    *out_size = 32; *out_align = 8; return true;
  }
  if (strcmp(t, "mat2x3") == 0 || strcmp(t, "mat2x4") == 0) {
    *out_size = 32; *out_align = 16; return true;
  }
  if (strcmp(t, "mat3") == 0 || strcmp(t, "mat3x3") == 0 || strcmp(t, "mat3x4") == 0) {
    *out_size = 48; *out_align = 16; return true;
  }
  if (strcmp(t, "mat4x3") == 0 || strcmp(t, "mat4") == 0 || strcmp(t, "mat4x4") == 0) {
    *out_size = 64; *out_align = 16; return true;
  }
  if (structs && n_structs > 0) {
    for (size_t i = 0; i < n_structs; i++) {
      if (strcmp(structs[i].name, t) == 0 && structs[i].num_fields > 0) {
        if (depth >= MSL_MAX_TYPE_DEPTH || !visits_left || *visits_left == 0) {
          return false;
        }
        (*visits_left)--;
        size_t offset = 0;
        size_t max_align = 1;
        for (size_t f = 0; f < structs[i].num_fields; f++) {
          size_t arr_len = structs[i].fields[f].array_len;
          if (arr_len == 0) return false;
          size_t fsz = 0, fal = 1;
          if (!glsl_type_layout_impl(structs[i].fields[f].glsl_type, structs, n_structs,
                                     depth + 1, visits_left, &fsz, &fal)) {
            return false;
          }
          if (fal == 0) fal = 1;
          if (fal > max_align) max_align = fal;
          size_t rem = offset % fal;
          if (rem != 0) {
            size_t pad = fal - rem;
            if (offset > SIZE_MAX - pad) return false;
            offset += pad;
          }
          if (fsz > 0 && arr_len > SIZE_MAX / fsz) return false;
          size_t field_bytes = fsz * arr_len;
          if (offset > SIZE_MAX - field_bytes) return false;
          offset += field_bytes;
        }
        size_t rem = offset % max_align;
        if (rem != 0) {
          size_t pad = max_align - rem;
          if (offset > SIZE_MAX - pad) return false;
          offset += pad;
        }
        *out_size = offset ? offset : 16;
        *out_align = max_align;
        return true;
      }
    }
  }
  *out_size = 16;
  *out_align = 16;
  return true;
}

static bool glsl_type_layout(const char *t,
                             const msl_struct_t *structs,
                             size_t n_structs,
                             size_t *out_size,
                             size_t *out_align) {
  size_t visits_left = MSL_MAX_TYPE_VISITS;
  return glsl_type_layout_impl(t, structs, n_structs, 0, &visits_left, out_size, out_align);
}

/* Estimate byte size of a hoisted GLSL shared declaration like `float partial[256]`. */
static bool estimate_shared_decl_bytes(const char *decl,
                                       size_t len,
                                       const msl_struct_t *structs,
                                       size_t n_structs,
                                       size_t *out_bytes) {
  *out_bytes = 0;
  size_t i = 0;
  while (i < len && isspace((unsigned char)decl[i])) i++;
  if (i >= len || !is_ident_start(decl[i])) return true;
  size_t ts = i;
  while (i < len && is_ident_char(decl[i])) i++;
  char tname[128] = {0};
  size_t tlen = i - ts;
  if (tlen >= sizeof(tname)) tlen = sizeof(tname) - 1;
  memcpy(tname, decl + ts, tlen);
  size_t elem_bytes = 16, elem_align = 16;
  if (!glsl_type_layout(tname, structs, n_structs, &elem_bytes, &elem_align)) {
    return false;
  }

  size_t total_elems = 1;
  while (i < len) {
    if (decl[i] == '[') {
      i++;
      while (i < len && isspace((unsigned char)decl[i])) i++;
      unsigned long dim = 0;
      bool has_digit = false;
      while (i < len && isdigit((unsigned char)decl[i])) {
        has_digit = true;
        if (dim < 1000000ul) dim = dim * 10ul + (unsigned long)(decl[i] - '0');
        i++;
      }
      if (has_digit && dim > 0) {
        if (total_elems > SIZE_MAX / dim) {
          *out_bytes = SIZE_MAX;
          return true;
        }
        total_elems *= (size_t)dim;
      }
      while (i < len && decl[i] != ']') i++;
    }
    if (i < len) i++;
  }
  if (elem_bytes > SIZE_MAX / total_elems) {
    *out_bytes = SIZE_MAX;
    return true;
  }
  *out_bytes = elem_bytes * total_elems;
  return true;
}

/* Linear-time hoisting of `threadgroup <T> <decl>;` statements out of kernel body. */
static bool hoist_threadgroup_vars(const char *body,
                                   size_t len,
                                   const msl_struct_t *structs,
                                   size_t n_structs,
                                   const rewrite_ctx_t *ctx,
                                   strbuf_t *shared_out,
                                   size_t *hoisted_bytes_out,
                                   strbuf_t *body_out) {
  size_t i = 0;
  size_t seg_start = 0;
  while (i < len) {
    if (match_word_at(body, len, i, "threadgroup")) {
      size_t semi = i + 11;
      while (semi < len && body[semi] != ';') semi++;
      if (semi >= len) break;
      if (i > seg_start) {
        if (!rewrite_code_tokens(body + seg_start, i - seg_start, ctx, 0, body_out)) return false;
      }
      sb_append(shared_out, "shared ");
      size_t decl_start = shared_out->len;
      if (!rewrite_code_tokens(body + i + 11, semi - (i + 11), ctx, 0, shared_out)) return false;
      if (hoisted_bytes_out && shared_out->data && shared_out->len > decl_start) {
        size_t est = 0;
        if (!estimate_shared_decl_bytes(shared_out->data + decl_start,
                                        shared_out->len - decl_start,
                                        structs,
                                        n_structs,
                                        &est)) {
          set_err(ctx->err_buf, ctx->err_cap, "cannot compute layout for threadgroup variable");
          return false;
        }
        if (est > SIZE_MAX - *hoisted_bytes_out) *hoisted_bytes_out = SIZE_MAX;
        else *hoisted_bytes_out += est;
      }
      sb_append(shared_out, ";\n");
      i = semi + 1;
      seg_start = i;
      continue;
    }
    i++;
  }
  if (len > seg_start) {
    if (!rewrite_code_tokens(body + seg_start, len - seg_start, ctx, 0, body_out)) return false;
  }
  return !shared_out->oom && !body_out->oom;
}

/* Parse MSL texture type prefix (e.g. texture2d<float, access::sample>, depth2d<float>). */
static bool parse_texture_type_decl(const char *decl,
                                    size_t decl_len,
                                    char *out_glsl_tex_type,
                                    size_t glsl_cap,
                                    char *out_sampler_ctor,
                                    size_t ctor_cap,
                                    char *out_shadow_ctor,
                                    size_t shadow_cap,
                                    char *out_coord_ivec,
                                    size_t coord_cap,
                                    bool *out_is_storage,
                                    bool *out_is_writeonly,
                                    bool *out_is_depth) {
  *out_is_storage = false;
  *out_is_writeonly = false;
  *out_is_depth = false;

  const char *p = decl;
  size_t rem = decl_len;
  while (rem > 0 && isspace((unsigned char)*p)) { p++; rem--; }

  const char *dim_suffix = "2D";
  const char *coord_iv = "ivec2";
  if (rem >= 15 && memcmp(p, "texture2d_array", 15) == 0 && (rem == 15 || !is_ident_char(p[15]))) {
    dim_suffix = "2DArray";
    coord_iv = "ivec3";
  } else if (rem >= 11 && memcmp(p, "texturecube", 11) == 0 && (rem == 11 || !is_ident_char(p[11]))) {
    dim_suffix = "Cube";
    coord_iv = "ivec3";
  } else if (rem >= 9 && memcmp(p, "texture3d", 9) == 0 && (rem == 9 || !is_ident_char(p[9]))) {
    dim_suffix = "3D";
    coord_iv = "ivec3";
  } else if (rem >= 9 && memcmp(p, "texture1d", 9) == 0 && (rem == 9 || !is_ident_char(p[9]))) {
    dim_suffix = "1D";
    coord_iv = "int";
  } else if (rem >= 7 && memcmp(p, "depth2d", 7) == 0 && (rem == 7 || !is_ident_char(p[7]))) {
    dim_suffix = "2D";
    coord_iv = "ivec2";
    *out_is_depth = true;
  } else if (rem >= 9 && memcmp(p, "texture2d", 9) == 0 && (rem == 9 || !is_ident_char(p[9]))) {
    dim_suffix = "2D";
    coord_iv = "ivec2";
  } else {
    return false;
  }

  /* Inspect template arguments <T, access::...>. */
  const char *prefix = "";
  const char *img_fmt = "rgba32f";
  const char *lt = memchr(p, '<', rem);
  const char *gt = lt ? memchr(lt, '>', (size_t)((p + rem) - lt)) : NULL;
  if (lt && gt && gt > lt + 1) {
    size_t tlen = (size_t)(gt - (lt + 1));
    const char *ts = lt + 1;
    if (find_substr_n(ts, tlen, "access::write") != NULL) {
      *out_is_storage = true;
      *out_is_writeonly = true;
    } else if (find_substr_n(ts, tlen, "access::read_write") != NULL) {
      *out_is_storage = true;
    }
    /* First template param: float / half / uint / int / ushort / short. */
    size_t k = 0;
    while (k < tlen && isspace((unsigned char)ts[k])) k++;
    if (match_word_at(ts, tlen, k, "uint") || match_word_at(ts, tlen, k, "ushort") ||
        match_word_at(ts, tlen, k, "uchar")) {
      prefix = "u";
      img_fmt = "rgba32ui";
    } else if (match_word_at(ts, tlen, k, "int") || match_word_at(ts, tlen, k, "short") ||
               match_word_at(ts, tlen, k, "char")) {
      prefix = "i";
      img_fmt = "rgba32i";
    }
  }

  if (*out_is_storage) {
    snprintf(out_glsl_tex_type, glsl_cap, "%s, %simage%s", img_fmt, prefix, dim_suffix);
  } else {
    snprintf(out_glsl_tex_type, glsl_cap, "%stexture%s", prefix, dim_suffix);
  }
  snprintf(out_sampler_ctor, ctor_cap, "%ssampler%s", prefix, dim_suffix);
  snprintf(out_shadow_ctor, shadow_cap, "sampler%sShadow", dim_suffix);
  snprintf(out_coord_ivec, coord_cap, "%s", coord_iv);
  return true;
}

typedef struct {
  unsigned long idx;
  char glsl_type[128];
  bool is_atomic;
} tg_param_t;

static bool decl_has_atomic_type(const char *s, size_t len) {
  for (size_t k = 0; k < len; k++) {
    if (match_word_at(s, len, k, "atomic_uint") ||
        match_word_at(s, len, k, "atomic_int") ||
        match_word_at(s, len, k, "atomic_ulong") ||
        match_word_at(s, len, k, "atomic_long") ||
        match_word_at(s, len, k, "atomic_float") ||
        match_word_at(s, len, k, "atomic")) {
      return true;
    }
  }
  return false;
}

static bool parse_fn_params(msl_stage_t stage,
                            const char *params,
                            size_t len,
                            const msl_struct_t *structs,
                            size_t n_structs,
                            ext_flags_t *ext,
                            uint32_t *binding_mask,
                            uint32_t *readonly_mask,
                            uint32_t *texture_mask,
                            uint32_t *storage_tex_mask,
                            uint32_t *sampler_mask,
                            uint32_t *vertex_input_mask,
                            uint32_t *varying_in_count,
                            strbuf_t *bindings_out,
                            strbuf_t *io_out,
                            strbuf_t *prologue_out,
                            tg_param_t *tg_params,
                            size_t *num_tg_params,
                            size_t max_tg_params,
                            ident_remap_t *remaps,
                            size_t *num_remaps,
                            size_t max_remaps,
                            tex_binding_t *texs,
                            size_t *num_texs,
                            size_t max_texs,
                            char *err_buf,
                            size_t err_cap) {
  uint32_t desc_set = (stage == MSL_STAGE_FRAGMENT) ? 1u : 0u;
  size_t i = 0;
  while (i < len) {
    size_t st = i;
    size_t depth = 0;
    while (i < len) {
      if (params[i] == '(' || params[i] == '[' || params[i] == '<') {
        if (++depth > MSL_MAX_NESTING_DEPTH) {
          set_err(err_buf, err_cap, "parameter nesting depth exceeds limit (%u)",
                  (unsigned)MSL_MAX_NESTING_DEPTH);
          return false;
        }
      } else if (params[i] == ')' || params[i] == ']' || params[i] == '>') {
        if (depth > 0) depth--;
      } else if (params[i] == ',' && depth == 0) break;
      i++;
    }
    size_t plen = i - st;
    if (i < len && params[i] == ',') i++;

    const char *p = params + st;
    while (plen > 0 && isspace((unsigned char)*p)) { p++; plen--; }
    while (plen > 0 && isspace((unsigned char)p[plen - 1])) plen--;
    if (plen == 0) continue;

    const char *attr_open = NULL;
    const char *attr_close = NULL;
    for (size_t k = 0; k + 1 < plen; k++) {
      if (p[k] == '[' && p[k + 1] == '[') {
        attr_open = p + k + 2;
        for (size_t m = k + 2; m + 1 < plen; m++) {
          if (p[m] == ']' && p[m + 1] == ']') {
            attr_close = p + m;
            break;
          }
        }
        break;
      }
    }
    if (!attr_open || !attr_close) {
      snprintf(err_buf, err_cap, "shader parameter missing [[...]] attribute");
      return false;
    }

    char attr[128] = {0};
    trim_copy(attr_open, (size_t)(attr_close - attr_open), attr, sizeof(attr));

    const char *decl_end = attr_open - 2;
    while (decl_end > p && isspace((unsigned char)decl_end[-1])) decl_end--;
    const char *name_s = decl_end;
    while (name_s > p && is_ident_char(name_s[-1])) name_s--;
    if (name_s == decl_end) {
      snprintf(err_buf, err_cap, "shader parameter missing identifier name");
      return false;
    }
    char pname[64] = {0};
    size_t pnl = (size_t)(decl_end - name_s);
    if (pnl >= sizeof(pname)) pnl = sizeof(pname) - 1;
    memcpy(pname, name_s, pnl);
    const char *esc_pname = map_msl_ident(pname, pnl, NULL);
    const char *glsl_pname = esc_pname ? esc_pname : pname;

    const char *type_end = name_s;
    bool is_ptr = false;
    bool is_ref = false;
    bool is_const = false;
    for (const char *q = p; q < type_end; q++) {
      if (*q == '*') is_ptr = true;
      if (*q == '&') is_ref = true;
    }
    for (size_t k = 0; k < (size_t)(type_end - p); k++) {
      if (match_word_at(p, (size_t)(type_end - p), k, "const") ||
          match_word_at(p, (size_t)(type_end - p), k, "constant")) {
        is_const = true;
        break;
      }
    }

    char tbuf[128] = {0};
    translate_type_str(p, (size_t)(type_end - p), tbuf, sizeof(tbuf), ext);

    if (strncmp(attr, "buffer(", 7) == 0) {
      unsigned long slot = 0;
      if (!parse_uint_in_parens(attr + 7, &slot) || slot >= 31) {
        snprintf(err_buf, err_cap, "invalid or out-of-range buffer attribute [[%s]]", attr);
        return false;
      }
      *binding_mask |= (1u << slot);
      if (is_ref && !is_ptr) {
        *readonly_mask |= (1u << slot);
        sb_printf(bindings_out,
                  "layout(std430, set = %u, binding = %lu) readonly buffer _KmtlUBuf%lu { %s val; } _kmtl_ubuf%lu;\n",
                  desc_set, slot, slot, tbuf, slot);
        if (*num_remaps < max_remaps) {
          snprintf(remaps[*num_remaps].from, sizeof(remaps[*num_remaps].from), "%s", pname);
          snprintf(remaps[*num_remaps].to, sizeof(remaps[*num_remaps].to), "_kmtl_ubuf%lu.val", slot);
          (*num_remaps)++;
        }
      } else {
        if (is_const) *readonly_mask |= (1u << slot);
        sb_printf(bindings_out,
                  "layout(std430, set = %u, binding = %lu) %sbuffer _KmtlBuf%lu { %s data[]; } _kmtl_buf%lu;\n",
                  desc_set, slot, is_const ? "readonly " : "", slot, tbuf, slot);
        if (*num_remaps < max_remaps) {
          snprintf(remaps[*num_remaps].from, sizeof(remaps[*num_remaps].from), "%s", pname);
          snprintf(remaps[*num_remaps].to, sizeof(remaps[*num_remaps].to), "_kmtl_buf%lu.data", slot);
          (*num_remaps)++;
        }
      }
    } else if (strncmp(attr, "texture(", 8) == 0) {
      unsigned long slot = 0;
      if (!parse_uint_in_parens(attr + 8, &slot) || slot >= 16) {
        snprintf(err_buf, err_cap, "invalid or out-of-range texture attribute [[%s]]", attr);
        return false;
      }
      char glsl_tex_type[64] = {0};
      char sampler_ctor[32] = {0};
      char shadow_ctor[32] = {0};
      char coord_ivec[16] = {0};
      bool is_storage = false;
      bool is_writeonly = false;
      bool is_depth = false;
      if (!parse_texture_type_decl(p, (size_t)(type_end - p),
                                   glsl_tex_type, sizeof(glsl_tex_type),
                                   sampler_ctor, sizeof(sampler_ctor),
                                   shadow_ctor, sizeof(shadow_ctor),
                                   coord_ivec, sizeof(coord_ivec),
                                   &is_storage, &is_writeonly, &is_depth)) {
        snprintf(err_buf, err_cap, "unsupported Metal texture type for [[%s]]", attr);
        return false;
      }
      *texture_mask |= (1u << slot);
      if (is_storage) {
        *storage_tex_mask |= (1u << slot);
        const char *comma = strchr(glsl_tex_type, ',');
        char fmt_part[32] = "rgba32f";
        const char *img_part = "image2D";
        if (comma) {
          size_t fl = (size_t)(comma - glsl_tex_type);
          if (fl < sizeof(fmt_part)) {
            memcpy(fmt_part, glsl_tex_type, fl);
            fmt_part[fl] = '\0';
          }
          img_part = comma + 2;
        }
        sb_printf(bindings_out,
                  "layout(set = %u, binding = %lu, %s) uniform %s%s _kmtl_tex%lu;\n",
                  desc_set, (unsigned long)MSL_TEX_BIND_BASE + slot, fmt_part,
                  is_writeonly ? "writeonly " : "", img_part, slot);
      } else {
        sb_printf(bindings_out,
                  "layout(set = %u, binding = %lu) uniform %s _kmtl_tex%lu;\n",
                  desc_set, (unsigned long)MSL_TEX_BIND_BASE + slot, glsl_tex_type, slot);
      }
      if (*num_texs < max_texs) {
        tex_binding_t *tb = &texs[*num_texs];
        memset(tb, 0, sizeof(*tb));
        snprintf(tb->msl_name, sizeof(tb->msl_name), "%s", pname);
        snprintf(tb->glsl_name, sizeof(tb->glsl_name), "_kmtl_tex%lu", slot);
        snprintf(tb->sampler_ctor, sizeof(tb->sampler_ctor), "%s", sampler_ctor);
        snprintf(tb->shadow_ctor, sizeof(tb->shadow_ctor), "%s", shadow_ctor);
        snprintf(tb->coord_ivec, sizeof(tb->coord_ivec), "%s", coord_ivec);
        tb->is_storage = is_storage;
        tb->is_depth = is_depth;
        (*num_texs)++;
      }
    } else if (strncmp(attr, "sampler(", 8) == 0) {
      unsigned long slot = 0;
      if (!parse_uint_in_parens(attr + 8, &slot) || slot >= 16) {
        snprintf(err_buf, err_cap, "invalid or out-of-range sampler attribute [[%s]]", attr);
        return false;
      }
      *sampler_mask |= (1u << slot);
      sb_printf(bindings_out,
                "layout(set = %u, binding = %lu) uniform sampler _kmtl_samp%lu;\n",
                desc_set, (unsigned long)MSL_SAMP_BIND_BASE + slot, slot);
      if (*num_remaps < max_remaps) {
        snprintf(remaps[*num_remaps].from, sizeof(remaps[*num_remaps].from), "%s", pname);
        snprintf(remaps[*num_remaps].to, sizeof(remaps[*num_remaps].to), "_kmtl_samp%lu", slot);
        (*num_remaps)++;
      }
    } else if (strcmp(attr, "stage_in") == 0) {
      if (stage == MSL_STAGE_COMPUTE) {
        snprintf(err_buf, err_cap, "[[stage_in]] is not valid in compute kernels");
        return false;
      }
      const msl_struct_t *st_def = find_struct(structs, n_structs, tbuf);
      if (!st_def) {
        snprintf(err_buf, err_cap, "[[stage_in]] struct '%s' not found", tbuf);
        return false;
      }
      sb_printf(prologue_out, "  %s %s;\n", tbuf, glsl_pname);
      if (stage == MSL_STAGE_VERTEX) {
        for (size_t fi = 0; fi < st_def->num_fields; fi++) {
          const msl_struct_field_t *f = &st_def->fields[fi];
          uint32_t loc = f->has_attr_idx ? f->attr_idx : (uint32_t)fi;
          if (loc < 32u) *vertex_input_mask |= (1u << loc);
          sb_printf(io_out, "layout(location = %u) in %s _kmtl_attr_%u;\n", loc, f->glsl_type, loc);
          sb_printf(prologue_out, "  %s.%s = _kmtl_attr_%u;\n", glsl_pname, f->name, loc);
        }
      } else {
        uint32_t next_loc = 0;
        for (size_t fi = 0; fi < st_def->num_fields; fi++) {
          const msl_struct_field_t *f = &st_def->fields[fi];
          if (f->is_position) {
            sb_printf(prologue_out, "  %s.%s = gl_FragCoord;\n", glsl_pname, f->name);
            continue;
          }
          if (f->is_point_size) continue;
          uint32_t loc = f->has_user_loc ? f->user_loc : next_loc++;
          (*varying_in_count)++;
          bool need_flat = f->is_flat || is_integer_glsl_type(f->glsl_type);
          sb_printf(io_out, "layout(location = %u) %sin %s _kmtl_vin_%u;\n",
                    loc, need_flat ? "flat " : "", f->glsl_type, loc);
          sb_printf(prologue_out, "  %s.%s = _kmtl_vin_%u;\n", glsl_pname, f->name, loc);
        }
      }
    } else if (stage == MSL_STAGE_VERTEX && strcmp(attr, "vertex_id") == 0) {
      sb_printf(prologue_out, "  %s %s = %s(gl_VertexIndex);\n", tbuf, glsl_pname, tbuf);
    } else if (stage == MSL_STAGE_VERTEX && strcmp(attr, "instance_id") == 0) {
      sb_printf(prologue_out, "  %s %s = %s(gl_InstanceIndex);\n", tbuf, glsl_pname, tbuf);
    } else if (stage == MSL_STAGE_VERTEX && strcmp(attr, "base_vertex") == 0) {
      sb_printf(prologue_out, "  %s %s = %s(gl_BaseVertex);\n", tbuf, glsl_pname, tbuf);
    } else if (stage == MSL_STAGE_VERTEX && strcmp(attr, "base_instance") == 0) {
      sb_printf(prologue_out, "  %s %s = %s(gl_BaseInstance);\n", tbuf, glsl_pname, tbuf);
    } else if (stage == MSL_STAGE_FRAGMENT && strcmp(attr, "position") == 0) {
      sb_printf(prologue_out, "  %s %s = gl_FragCoord;\n", tbuf, glsl_pname);
    } else if (stage == MSL_STAGE_FRAGMENT && strcmp(attr, "front_facing") == 0) {
      sb_printf(prologue_out, "  %s %s = gl_FrontFacing;\n", tbuf, glsl_pname);
    } else if (stage == MSL_STAGE_FRAGMENT && strcmp(attr, "sample_id") == 0) {
      sb_printf(prologue_out, "  %s %s = %s(gl_SampleID);\n", tbuf, glsl_pname, tbuf);
    } else if (stage == MSL_STAGE_FRAGMENT && strcmp(attr, "primitive_id") == 0) {
      sb_printf(prologue_out, "  %s %s = %s(gl_PrimitiveID);\n", tbuf, glsl_pname, tbuf);
    } else if (stage == MSL_STAGE_FRAGMENT && strcmp(attr, "point_coord") == 0) {
      sb_printf(prologue_out, "  %s %s = gl_PointCoord;\n", tbuf, glsl_pname);
    } else if (stage == MSL_STAGE_COMPUTE && strncmp(attr, "threadgroup(", 12) == 0) {
      unsigned long idx = 0;
      if (!parse_uint_in_parens(attr + 12, &idx) || idx >= MSL_MAX_TG_SLOTS) {
        snprintf(err_buf, err_cap, "invalid threadgroup attribute [[%s]]", attr);
        return false;
      }
      for (size_t k = 0; k < *num_tg_params; k++) {
        if (tg_params[k].idx == idx) {
          snprintf(err_buf, err_cap, "duplicate threadgroup slot [[%s]]", attr);
          return false;
        }
      }
      if (*num_tg_params >= max_tg_params) {
        snprintf(err_buf, err_cap, "too many threadgroup parameters (max %zu)", max_tg_params);
        return false;
      }
      tg_params[*num_tg_params].idx = idx;
      tg_params[*num_tg_params].is_atomic = decl_has_atomic_type(p, (size_t)(name_s - p));
      snprintf(tg_params[*num_tg_params].glsl_type,
               sizeof(tg_params[*num_tg_params].glsl_type),
               "%s",
               tbuf);
      (*num_tg_params)++;
      if (*num_remaps < max_remaps) {
        snprintf(remaps[*num_remaps].from, sizeof(remaps[*num_remaps].from), "%s", pname);
        snprintf(remaps[*num_remaps].to, sizeof(remaps[*num_remaps].to), "_kmtl_tg%lu", idx);
        (*num_remaps)++;
      }
    } else if (stage == MSL_STAGE_COMPUTE && strcmp(attr, "thread_position_in_grid") == 0) {
      const char *sw = strcmp(tbuf, "uvec3") == 0 ? "" : (strcmp(tbuf, "uvec2") == 0 ? ".xy" : ".x");
      sb_printf(prologue_out, "  %s %s = gl_GlobalInvocationID%s;\n", tbuf, glsl_pname, sw);
    } else if (stage == MSL_STAGE_COMPUTE && strcmp(attr, "thread_position_in_threadgroup") == 0) {
      const char *sw = strcmp(tbuf, "uvec3") == 0 ? "" : (strcmp(tbuf, "uvec2") == 0 ? ".xy" : ".x");
      sb_printf(prologue_out, "  %s %s = gl_LocalInvocationID%s;\n", tbuf, glsl_pname, sw);
    } else if (stage == MSL_STAGE_COMPUTE && strcmp(attr, "threadgroup_position_in_grid") == 0) {
      const char *sw = strcmp(tbuf, "uvec3") == 0 ? "" : (strcmp(tbuf, "uvec2") == 0 ? ".xy" : ".x");
      sb_printf(prologue_out, "  %s %s = gl_WorkGroupID%s;\n", tbuf, glsl_pname, sw);
    } else if (stage == MSL_STAGE_COMPUTE && strcmp(attr, "thread_index_in_threadgroup") == 0) {
      sb_printf(prologue_out, "  %s %s = gl_LocalInvocationIndex;\n", tbuf, glsl_pname);
    } else if (stage == MSL_STAGE_COMPUTE && strcmp(attr, "threads_per_threadgroup") == 0) {
      const char *sw = strcmp(tbuf, "uvec3") == 0 ? "" : (strcmp(tbuf, "uvec2") == 0 ? ".xy" : ".x");
      sb_printf(prologue_out, "  %s %s = gl_WorkGroupSize%s;\n", tbuf, glsl_pname, sw);
    } else if (stage == MSL_STAGE_COMPUTE && strcmp(attr, "threads_per_grid") == 0) {
      const char *sw = strcmp(tbuf, "uvec3") == 0 ? "" : (strcmp(tbuf, "uvec2") == 0 ? ".xy" : ".x");
      sb_printf(prologue_out, "  %s %s = (gl_NumWorkGroups * gl_WorkGroupSize)%s;\n", tbuf, glsl_pname, sw);
    } else if (stage == MSL_STAGE_COMPUTE && strcmp(attr, "thread_index_in_simdgroup") == 0) {
      ext->uses_subgroup = true;
      sb_printf(prologue_out, "  %s %s = gl_SubgroupInvocationID;\n", tbuf, glsl_pname);
    } else if (stage == MSL_STAGE_COMPUTE && strcmp(attr, "simdgroup_index_in_threadgroup") == 0) {
      ext->uses_subgroup = true;
      sb_printf(prologue_out, "  %s %s = gl_SubgroupID;\n", tbuf, glsl_pname);
    } else if (stage == MSL_STAGE_COMPUTE && strcmp(attr, "threads_per_simdgroup") == 0) {
      ext->uses_subgroup = true;
      sb_printf(prologue_out, "  %s %s = gl_SubgroupSize;\n", tbuf, glsl_pname);
    } else if (stage == MSL_STAGE_COMPUTE && strcmp(attr, "simdgroups_per_threadgroup") == 0) {
      ext->uses_subgroup = true;
      sb_printf(prologue_out, "  %s %s = gl_NumSubgroups;\n", tbuf, glsl_pname);
    } else {
      snprintf(err_buf, err_cap, "unsupported Metal shader attribute [[%s]]", attr);
      return false;
    }
  }
  return true;
}

static bool emit_graphics_entry_wrapper(const fn_span_t *fn,
                                        const msl_struct_t *structs,
                                        size_t n_structs,
                                        ext_flags_t *ext,
                                        uint32_t *color_output_mask,
                                        uint32_t *varying_out_count,
                                        bool *writes_depth,
                                        strbuf_t *io_out,
                                        strbuf_t *main_out,
                                        char *ret_glsl_type,
                                        size_t ret_cap,
                                        char *err_buf,
                                        size_t err_cap) {
  translate_type_str(fn->ret_type_raw, strlen(fn->ret_type_raw), ret_glsl_type, ret_cap, ext);
  if (ret_glsl_type[0] == '\0') {
    snprintf(err_buf, err_cap, "invalid return type for shader '%s'", fn->name);
    return false;
  }

  if (strcmp(ret_glsl_type, "void") == 0) {
    sb_append(main_out, "void main() {\n  _kmtl_entry();\n}\n");
    return true;
  }

  const msl_struct_t *st_def = find_struct(structs, n_structs, ret_glsl_type);

  if (fn->stage == MSL_STAGE_VERTEX) {
    if (st_def) {
      sb_printf(main_out, "void main() {\n  %s _kmtl_ret = _kmtl_entry();\n", ret_glsl_type);
      uint32_t next_loc = 0;
      for (size_t fi = 0; fi < st_def->num_fields; fi++) {
        const msl_struct_field_t *f = &st_def->fields[fi];
        if (f->is_position) {
          sb_printf(main_out, "  gl_Position = _kmtl_ret.%s;\n", f->name);
        } else if (f->is_point_size) {
          sb_printf(main_out, "  gl_PointSize = _kmtl_ret.%s;\n", f->name);
        } else {
          uint32_t loc = f->has_user_loc ? f->user_loc : next_loc++;
          (*varying_out_count)++;
          bool need_flat = f->is_flat || is_integer_glsl_type(f->glsl_type);
          sb_printf(io_out, "layout(location = %u) %sout %s _kmtl_vout_%u;\n",
                    loc, need_flat ? "flat " : "", f->glsl_type, loc);
          sb_printf(main_out, "  _kmtl_vout_%u = _kmtl_ret.%s;\n", loc, f->name);
        }
      }
      sb_append(main_out, "}\n");
    } else {
      /* Direct vec4 return from vertex shader -> gl_Position. */
      sb_append(main_out, "void main() {\n  gl_Position = _kmtl_entry();\n}\n");
    }
    return true;
  }

  if (fn->stage == MSL_STAGE_FRAGMENT) {
    if (st_def) {
      sb_printf(main_out, "void main() {\n  %s _kmtl_ret = _kmtl_entry();\n", ret_glsl_type);
      uint32_t next_color = 0;
      for (size_t fi = 0; fi < st_def->num_fields; fi++) {
        const msl_struct_field_t *f = &st_def->fields[fi];
        if (f->is_depth) {
          *writes_depth = true;
          sb_printf(main_out, "  gl_FragDepth = float(_kmtl_ret.%s);\n", f->name);
        } else {
          uint32_t cidx = f->has_color_idx ? f->color_idx : next_color++;
          if (cidx < 32u) *color_output_mask |= (1u << cidx);
          if (strcmp(f->glsl_type, "f16vec4") == 0) {
            sb_printf(io_out, "layout(location = %u) out vec4 _kmtl_color_%u;\n", cidx, cidx);
            sb_printf(main_out, "  _kmtl_color_%u = vec4(_kmtl_ret.%s);\n", cidx, f->name);
          } else {
            sb_printf(io_out, "layout(location = %u) out %s _kmtl_color_%u;\n", cidx, f->glsl_type, cidx);
            sb_printf(main_out, "  _kmtl_color_%u = _kmtl_ret.%s;\n", cidx, f->name);
          }
        }
      }
      sb_append(main_out, "}\n");
    } else {
      uint32_t cidx = 0;
      if (strncmp(fn->ret_attr, "color(", 6) == 0) {
        unsigned long v = 0;
        if (parse_uint_in_parens(fn->ret_attr + 6, &v) && v < 8ul) {
          cidx = (uint32_t)v;
        }
      }
      if (cidx < 32u) *color_output_mask |= (1u << cidx);
      if (strcmp(ret_glsl_type, "f16vec4") == 0) {
        sb_printf(io_out, "layout(location = %u) out vec4 _kmtl_color_%u;\n", cidx, cidx);
        sb_printf(main_out, "void main() {\n  _kmtl_color_%u = vec4(_kmtl_entry());\n}\n", cidx);
      } else {
        sb_printf(io_out, "layout(location = %u) out %s _kmtl_color_%u;\n", cidx, ret_glsl_type, cidx);
        sb_printf(main_out, "void main() {\n  _kmtl_color_%u = _kmtl_entry();\n}\n", cidx);
      }
    }
    return true;
  }

  snprintf(err_buf, err_cap, "unexpected shader stage");
  return false;
}

AIR2_MSL_HIDDEN bool air2_msl_translate_function_opts(const char *src,
                                                      size_t src_len,
                                                      const msl_macro_t *macros,
                                                      size_t num_macros,
                                                      const char *fn_name,
                                                      bool allow_graphics,
                                                      uint32_t max_tg_mem_bytes,
                                                      uint32_t local_size_spec_id_base,
                                                      msl_translate_result_t *out,
                                                      char *err_buf,
                                                      size_t err_cap) {
  if (!err_buf) err_cap = 0;
  if (!out) {
    set_err(err_buf, err_cap, "null translation output pointer");
    return false;
  }
  memset(out, 0, sizeof(*out));
  if (!src || src_len == 0 || !fn_name || !fn_name[0]) {
    set_err(err_buf, err_cap, "empty MSL source or function name");
    return false;
  }
  if (!validate_macros(macros, num_macros, err_buf, err_cap)) {
    return false;
  }
  uint32_t ls_base = local_size_spec_id_base ? local_size_spec_id_base : MSL_LOCAL_SIZE_ID_X;
  if (ls_base > UINT32_MAX - 2u) {
    set_err(err_buf, err_cap, "local_size_spec_id_base overflow");
    return false;
  }

  strbuf_t stripped;
  if (!strip_comments(src, src_len, &stripped)) {
    sb_free(&stripped);
    set_err(err_buf, err_cap, "invalid control byte or out of memory stripping comments");
    return false;
  }
  strbuf_t clean;
  if (!sanitize_directives(stripped.data, stripped.len, &clean, err_buf, err_cap)) {
    sb_free(&stripped);
    return false;
  }
  sb_free(&stripped);

  fn_span_t *spans = NULL;
  size_t n_fns = 0;
  if (!find_functions(clean.data, clean.len, &spans, &n_fns, err_buf, err_cap)) {
    sb_free(&clean);
    return false;
  }
  size_t target_idx = n_fns;
  for (size_t i = 0; i < n_fns; i++) {
    if (strcmp(spans[i].name, fn_name) == 0) {
      target_idx = i;
      break;
    }
  }
  if (target_idx == n_fns) {
    free(spans);
    sb_free(&clean);
    set_err(err_buf, err_cap, "function '%s' not found in MSL library", fn_name);
    return false;
  }
  if (!allow_graphics && spans[target_idx].stage != MSL_STAGE_COMPUTE) {
    free(spans);
    sb_free(&clean);
    set_err(err_buf, err_cap, "graphics function '%s' rejected in compute-only mode", fn_name);
    return false;
  }

  msl_struct_t *structs = calloc(MSL_MAX_STRUCTS, sizeof(*structs));
  if (!structs) {
    free(spans);
    sb_free(&clean);
    set_err(err_buf, err_cap, "out of memory allocating struct table");
    return false;
  }
  size_t n_structs = 0;
  if (!parse_structs(clean.data, clean.len, structs, MSL_MAX_STRUCTS, &n_structs, err_buf, err_cap)) {
    free(structs);
    free(spans);
    sb_free(&clean);
    return false;
  }

  ext_flags_t ext;
  memset(&ext, 0, sizeof(ext));

  strbuf_t top_level, bindings, io_decls, shared_decls, prologue, body_glsl, main_wrapper;
  sb_init(&top_level);
  sb_init(&bindings);
  sb_init(&io_decls);
  sb_init(&shared_decls);
  sb_init(&prologue);
  sb_init(&body_glsl);
  sb_init(&main_wrapper);

  bool ok = true;
  size_t cur = 0;
  for (size_t i = 0; i < n_fns && ok; i++) {
    if (spans[i].start > cur) {
      ok = translate_top_level(clean.data + cur, spans[i].start - cur, ls_base, &ext, &top_level, err_buf, err_cap);
    }
    cur = spans[i].body_close + 1;
  }
  if (ok && cur < clean.len) {
    ok = translate_top_level(clean.data + cur, clean.len - cur, ls_base, &ext, &top_level, err_buf, err_cap);
  }

  fn_span_t *fn = &spans[target_idx];
  tg_param_t tg_params[MSL_MAX_TG_SLOTS];
  size_t num_tg_params = 0;
  ident_remap_t remaps[64];
  size_t num_remaps = 0;
  tex_binding_t texs[16];
  size_t num_texs = 0;
  uint32_t binding_mask = 0;
  uint32_t readonly_mask = 0;
  uint32_t texture_mask = 0;
  uint32_t storage_tex_mask = 0;
  uint32_t sampler_mask = 0;
  uint32_t vertex_input_mask = 0;
  uint32_t color_output_mask = 0;
  uint32_t varying_in_count = 0;
  uint32_t varying_out_count = 0;
  bool writes_depth = false;

  if (ok) {
    ok = parse_fn_params(fn->stage,
                         clean.data + fn->params_open + 1,
                         fn->params_close - fn->params_open - 1,
                         structs,
                         n_structs,
                         &ext,
                         &binding_mask,
                         &readonly_mask,
                         &texture_mask,
                         &storage_tex_mask,
                         &sampler_mask,
                         &vertex_input_mask,
                         &varying_in_count,
                         &bindings,
                         &io_decls,
                         &prologue,
                         tg_params,
                         &num_tg_params,
                         MSL_MAX_TG_SLOTS,
                         remaps,
                         &num_remaps,
                         64,
                         texs,
                         &num_texs,
                         16,
                         err_buf,
                         err_cap);
  }

  char ret_glsl_type[128] = "void";
  if (ok && fn->stage != MSL_STAGE_COMPUTE) {
    ok = emit_graphics_entry_wrapper(fn, structs, n_structs, &ext,
                                     &color_output_mask, &varying_out_count, &writes_depth,
                                     &io_decls, &main_wrapper,
                                     ret_glsl_type, sizeof(ret_glsl_type), err_buf, err_cap);
  }

  size_t hoisted_tg_bytes = 0;
  if (ok) {
    rewrite_ctx_t rctx = {remaps, num_remaps, texs, num_texs, &ext, err_buf, err_cap};
    if (fn->stage == MSL_STAGE_COMPUTE) {
      ok = hoist_threadgroup_vars(clean.data + fn->body_open + 1,
                                  fn->body_close - fn->body_open - 1,
                                  structs,
                                  n_structs,
                                  &rctx,
                                  &shared_decls,
                                  &hoisted_tg_bytes,
                                  &body_glsl);
    } else {
      ok = rewrite_code_tokens(clean.data + fn->body_open + 1,
                               fn->body_close - fn->body_open - 1,
                               &rctx,
                               0,
                               &body_glsl);
    }
  }

  msl_tg_slot_t out_tg_slots[MSL_MAX_TG_SLOTS];
  uint32_t out_num_tg_slots = 0u;
  if (ok && num_tg_params > 0) {
    uint32_t tg_budget = max_tg_mem_bytes ? max_tg_mem_bytes : MSL_DEF_TG_MEM_BYTES;
    if (tg_budget > MSL_MAX_TG_MEM_BYTES) tg_budget = MSL_MAX_TG_MEM_BYTES;
    size_t avail_bytes = (hoisted_tg_bytes < (size_t)tg_budget)
                             ? ((size_t)tg_budget - hoisted_tg_bytes)
                             : 0;
    size_t per_param_bytes = avail_bytes / num_tg_params;
    for (size_t k = 0; k < num_tg_params; k++) {
      size_t elem_bytes = 16, elem_align = 16;
      if (!glsl_type_layout(tg_params[k].glsl_type, structs, n_structs, &elem_bytes, &elem_align)) {
        set_err(err_buf, err_cap, "cannot compute layout for threadgroup element type '%s'",
                tg_params[k].glsl_type);
        ok = false;
        break;
      }
      if (elem_bytes == 0) elem_bytes = 4;
      size_t elem_count = per_param_bytes / elem_bytes;
      if (elem_count == 0) elem_count = 1;
      sb_printf(&shared_decls, "shared %s _kmtl_tg%lu[%zu];\n",
                tg_params[k].glsl_type, tg_params[k].idx, elem_count);
      bool slot_atomic = tg_params[k].is_atomic;
      if (!slot_atomic && body_glsl.data && body_glsl.len > 0) {
        char tg_sym[32];
        snprintf(tg_sym, sizeof(tg_sym), "_kmtl_tg%lu", tg_params[k].idx);
        size_t tg_sym_len = strlen(tg_sym);
        const char *body_end = body_glsl.data + body_glsl.len;
        const char *scan = body_glsl.data;
        while ((scan = find_substr_n(scan, (size_t)(body_end - scan), "atomic")) != NULL) {
          if (scan > body_glsl.data && is_ident_char(scan[-1])) {
            scan += 6;
            continue;
          }
          const char *p = scan + 6;
          while (p < body_end && is_ident_char(*p)) p++;
          while (p < body_end && isspace((unsigned char)*p)) p++;
          if (p >= body_end || *p != '(') {
            scan = p;
            continue;
          }
          const char *arg0_start = p + 1;
          const char *arg0_end = arg0_start;
          size_t arg_depth = 0;
          while (arg0_end < body_end) {
            if (*arg0_end == '(' || *arg0_end == '[') arg_depth++;
            else if (*arg0_end == ')' || *arg0_end == ']') {
              if (arg_depth == 0) break;
              arg_depth--;
            } else if (*arg0_end == ',' && arg_depth == 0) {
              break;
            }
            arg0_end++;
          }
          for (const char *h = arg0_start; h + tg_sym_len <= arg0_end; h++) {
            if (memcmp(h, tg_sym, tg_sym_len) == 0 &&
                (h == arg0_start || !is_ident_char(h[-1])) &&
                (h + tg_sym_len == arg0_end || !is_ident_char(h[tg_sym_len]))) {
              slot_atomic = true;
              break;
            }
          }
          if (slot_atomic) break;
          scan = arg0_start;
        }
      }
      if (out_num_tg_slots < MSL_MAX_TG_SLOTS) {
        out_tg_slots[out_num_tg_slots].slot = (uint32_t)tg_params[k].idx;
        out_tg_slots[out_num_tg_slots].elem_size = (uint32_t)elem_bytes;
        out_tg_slots[out_num_tg_slots].elem_align = (uint32_t)(elem_align ? elem_align : 1u);
        out_tg_slots[out_num_tg_slots].alloc_bytes = (uint32_t)(elem_bytes * elem_count);
        out_tg_slots[out_num_tg_slots].is_atomic = slot_atomic ? 1u : 0u;
        out_num_tg_slots++;
      }
    }
  }

  strbuf_t final_src;
  sb_init(&final_src);
  if (ok) {
    sb_append(&final_src, "#version 450\n");
    if (ext.uses_fp16) {
      sb_append(&final_src, "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable\n");
      sb_append(&final_src, "#extension GL_EXT_shader_16bit_storage : enable\n");
    }
    if (ext.uses_int16) {
      sb_append(&final_src, "#extension GL_EXT_shader_explicit_arithmetic_types_int16 : enable\n");
      if (!ext.uses_fp16) sb_append(&final_src, "#extension GL_EXT_shader_16bit_storage : enable\n");
    }
    if (ext.uses_int8) {
      sb_append(&final_src, "#extension GL_EXT_shader_explicit_arithmetic_types_int8 : enable\n");
      sb_append(&final_src, "#extension GL_EXT_shader_8bit_storage : enable\n");
    }
    if (ext.uses_int64) {
      sb_append(&final_src, "#extension GL_EXT_shader_explicit_arithmetic_types_int64 : enable\n");
    }
    if (ext.uses_subgroup) {
      sb_append(&final_src, "#extension GL_KHR_shader_subgroup_basic : enable\n");
      sb_append(&final_src, "#extension GL_KHR_shader_subgroup_arithmetic : enable\n");
      sb_append(&final_src, "#extension GL_KHR_shader_subgroup_ballot : enable\n");
      sb_append(&final_src, "#extension GL_KHR_shader_subgroup_shuffle : enable\n");
      sb_append(&final_src, "#extension GL_KHR_shader_subgroup_shuffle_relative : enable\n");
    }
    if (ext.uses_samplerless_tex) {
      sb_append(&final_src, "#extension GL_EXT_samplerless_texture_functions : enable\n");
    }
    if (fn->stage == MSL_STAGE_COMPUTE) {
      sb_printf(&final_src,
                "layout(local_size_x_id = %u, local_size_y_id = %u, local_size_z_id = %u) in;\n",
                ls_base, ls_base + 1u, ls_base + 2u);
    }
    size_t preamble_end = final_src.len;
    for (size_t m = 0; m < num_macros; m++) {
      sb_append(&final_src, "#define ");
      sb_append_n(&final_src, macros[m].key, macros[m].key_len);
      if (macros[m].val && macros[m].val_len > 0) {
        sb_append_c(&final_src, ' ');
        sb_append_n(&final_src, macros[m].val, macros[m].val_len);
      }
      sb_append_c(&final_src, '\n');
    }
    if (top_level.len > 0) sb_append_n(&final_src, top_level.data, top_level.len);
    sb_append_c(&final_src, '\n');
    if (bindings.len > 0) sb_append_n(&final_src, bindings.data, bindings.len);
    if (io_decls.len > 0) sb_append_n(&final_src, io_decls.data, io_decls.len);
    if (shared_decls.len > 0) sb_append_n(&final_src, shared_decls.data, shared_decls.len);
    if (fn->stage == MSL_STAGE_COMPUTE) {
      sb_append(&final_src, "void main() {\n");
      if (prologue.len > 0) sb_append_n(&final_src, prologue.data, prologue.len);
      if (body_glsl.len > 0) sb_append_n(&final_src, body_glsl.data, body_glsl.len);
      sb_append(&final_src, "\n}\n");
    } else {
      sb_printf(&final_src, "%s _kmtl_entry() {\n", ret_glsl_type);
      if (prologue.len > 0) sb_append_n(&final_src, prologue.data, prologue.len);
      if (body_glsl.len > 0) sb_append_n(&final_src, body_glsl.data, body_glsl.len);
      sb_append(&final_src, "\n}\n");
      sb_append_n(&final_src, main_wrapper.data, main_wrapper.len);
    }
    if (!final_src.oom && preamble_end <= final_src.len) {
      ok = verify_emitted_user_glsl(final_src.data + preamble_end, final_src.len - preamble_end, err_buf, err_cap);
    }
  }

  if (top_level.oom || bindings.oom || io_decls.oom || shared_decls.oom ||
      prologue.oom || body_glsl.oom || main_wrapper.oom || final_src.oom) {
    if (ok || (err_buf && err_cap > 0 && err_buf[0] == '\0')) {
      set_err(err_buf, err_cap, "out of memory translating MSL shader");
    }
    ok = false;
  }

  msl_stage_t out_stage = fn->stage;
  free(structs);
  free(spans);
  sb_free(&clean);
  sb_free(&top_level);
  sb_free(&bindings);
  sb_free(&io_decls);
  sb_free(&shared_decls);
  sb_free(&prologue);
  sb_free(&body_glsl);
  sb_free(&main_wrapper);

  if (!ok) {
    sb_free(&final_src);
    return false;
  }
  out->glsl = final_src.data;
  out->glsl_len = final_src.len;
  out->stage = out_stage;
  out->binding_mask = binding_mask;
  out->readonly_mask = readonly_mask;
  out->texture_mask = texture_mask;
  out->storage_tex_mask = storage_tex_mask;
  out->sampler_mask = sampler_mask;
  out->vertex_input_mask = vertex_input_mask;
  out->color_output_mask = color_output_mask;
  out->varying_count = (out_stage == MSL_STAGE_VERTEX) ? varying_out_count : varying_in_count;
  out->writes_depth = writes_depth;
  out->num_tg_slots = out_num_tg_slots;
  if (out_num_tg_slots > 0u) {
    memcpy(out->tg_slots, out_tg_slots, out_num_tg_slots * sizeof(msl_tg_slot_t));
  }
  return true;
}

AIR2_MSL_HIDDEN bool air2_msl_translate_function_ex(const char *src,
                                                    size_t src_len,
                                                    const msl_macro_t *macros,
                                                    size_t num_macros,
                                                    const char *fn_name,
                                                    bool allow_graphics,
                                                    uint32_t max_tg_mem_bytes,
                                                    msl_translate_result_t *out,
                                                    char *err_buf,
                                                    size_t err_cap) {
  return air2_msl_translate_function_opts(src, src_len, macros, num_macros, fn_name, allow_graphics,
                                          max_tg_mem_bytes, MSL_LOCAL_SIZE_ID_X, out, err_buf,
                                          err_cap);
}

AIR2_MSL_HIDDEN bool air2_msl_translate_function(const char *src,
                                                 size_t src_len,
                                                 const msl_macro_t *macros,
                                                 size_t num_macros,
                                                 const char *fn_name,
                                                 bool allow_graphics,
                                                 msl_translate_result_t *out,
                                                 char *err_buf,
                                                 size_t err_cap) {
  return air2_msl_translate_function_ex(src, src_len, macros, num_macros, fn_name, allow_graphics,
                                        MSL_DEF_TG_MEM_BYTES, out, err_buf, err_cap);
}

AIR2_MSL_HIDDEN bool air2_msl_translate_kernel(const char *src,
                                               size_t src_len,
                                               const msl_macro_t *macros,
                                               size_t num_macros,
                                               const char *kernel_name,
                                               msl_translate_result_t *out,
                                               char *err_buf,
                                               size_t err_cap) {
  return air2_msl_translate_function_ex(src, src_len, macros, num_macros, kernel_name, false,
                                        MSL_DEF_TG_MEM_BYTES, out, err_buf, err_cap);
}
