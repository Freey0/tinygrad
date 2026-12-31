"""
Bit-exact host C emulator and cycle counter for ESP32-S3 Xtensa PIE inline assembly.
Translates generated ESP32S3Renderer C+asm kernels into standard C, compiles with Apple clang,
executes on real NumPy buffers, and verifies bit-exact numerical equivalence against tinygrad CPU / NumPy
while counting real ESP32-S3 PIE hardware cycles.
"""
import ast, ctypes, os, re, subprocess, tempfile
import numpy as np

PIE_RUNTIME_H = r"""
#include <stdint.h>
#include <string.h>
#include <math.h>

typedef struct {
  uint8_t q[8][16];
  int64_t accx;
  int32_t qacc_s8[16];   // 20-bit signed saturating [-524288, 524287]
  int64_t qacc_s16[8];   // 40-bit signed saturating
  int qacc_is_s16;
  int sar;
  uint64_t cycles;
  uint64_t macs;
  uint64_t pie_insns;
  uint64_t fused_insns;
  uint64_t vld_u_insns;
  uint64_t vec_elems;
  uint64_t vst_bytes;
} PIEState;

static PIEState _pie;

void pie_reset_stats(void) {
  memset(&_pie, 0, sizeof(_pie));
}
void pie_get_stats(uint64_t *cycles, uint64_t *macs, uint64_t *pie_insns, uint64_t *fused_insns) {
  *cycles = _pie.cycles; *macs = _pie.macs; *pie_insns = _pie.pie_insns; *fused_insns = _pie.fused_insns;
}
void pie_get_stats_ext(uint64_t *cycles, uint64_t *macs, uint64_t *pie_insns, uint64_t *fused_insns, uint64_t *vld_u_insns) {
  *cycles = _pie.cycles; *macs = _pie.macs; *pie_insns = _pie.pie_insns; *fused_insns = _pie.fused_insns; *vld_u_insns = _pie.vld_u_insns;
}
void pie_get_stats_v2(uint64_t *cycles, uint64_t *macs, uint64_t *pie_insns, uint64_t *fused_insns, uint64_t *vld_u_insns, uint64_t *vec_elems, uint64_t *vst_bytes) {
  *cycles = _pie.cycles; *macs = _pie.macs; *pie_insns = _pie.pie_insns; *fused_insns = _pie.fused_insns; *vld_u_insns = _pie.vld_u_insns; *vec_elems = _pie.vec_elems; *vst_bytes = _pie.vst_bytes;
}

static inline int32_t sat_s8(int32_t v) { return v < -128 ? -128 : (v > 127 ? 127 : v); }
static inline int32_t sat_s16(int32_t v) { return v < -32768 ? -32768 : (v > 32767 ? 32767 : v); }
static inline int32_t sat_s32(int64_t v) { return v < -2147483648LL ? -2147483648 : (v > 2147483647LL ? 2147483647 : (int32_t)v); }
static inline int32_t sat_s20(int64_t v) { return v < -524288 ? -524288 : (v > 524287 ? 524287 : (int32_t)v); }
static inline int64_t sat_s40(int64_t v) {
  const int64_t mn = -(1LL << 39), mx = (1LL << 39) - 1;
  return v < mn ? mn : (v > mx ? mx : v);
}

static inline void pie_vld(int qd, const void *p) {
  const void *ap = (const void*)(((uintptr_t)p) & ~(uintptr_t)15);
  memcpy(_pie.q[qd], ap, 16);
  _pie.cycles += 1; _pie.pie_insns += 1;
}
static inline void pie_vld_l(int qd, const void *p) {
  memcpy(_pie.q[qd], (const void*)(((uintptr_t)p) & ~(uintptr_t)7), 8);
  _pie.cycles += 1; _pie.pie_insns += 1;
}
static inline void pie_vldbc_8(int qd, const void *p) {
  uint8_t v = *(const uint8_t*)p;
  memset(_pie.q[qd], v, 16);
  _pie.cycles += 1; _pie.pie_insns += 1;
}
static inline void pie_vldbc_16(int qd, const void *p) {
  uint16_t v; memcpy(&v, p, 2);
  for (int i = 0; i < 8; i++) memcpy(_pie.q[qd] + i*2, &v, 2);
  _pie.cycles += 1; _pie.pie_insns += 1;
}

static inline void pie_vldbc_32(int qd, const void *p) {
  for (int i = 0; i < 4; i++) memcpy(_pie.q[qd] + i*4, p, 4);
  _pie.cycles += 1; _pie.pie_insns += 1;
}
static inline void pie_vst(int qs, void *p) {
  void *ap = (void*)(((uintptr_t)p) & ~(uintptr_t)15);
  memcpy(ap, _pie.q[qs], 16);
  _pie.cycles += 1; _pie.pie_insns += 1; _pie.vst_bytes += 16;
}
static inline void pie_vst_l(int qs, void *p) {
  memcpy((void*)(((uintptr_t)p) & ~(uintptr_t)7), _pie.q[qs], 8);
  _pie.cycles += 1; _pie.pie_insns += 1; _pie.vst_bytes += 8;
}
static inline void pie_vst_h(int qs, void *p) {
  memcpy((void*)(((uintptr_t)p) & ~(uintptr_t)7), _pie.q[qs] + 8, 8);
  _pie.cycles += 1; _pie.pie_insns += 1; _pie.vst_bytes += 8;
}
// both change both of their operands
static inline void pie_vzip_8(int qa, int qb) {
  uint8_t t[32];
  for (int i = 0; i < 16; i++) { t[2*i] = _pie.q[qa][i]; t[2*i+1] = _pie.q[qb][i]; }
  memcpy(_pie.q[qa], t, 16); memcpy(_pie.q[qb], t + 16, 16);
  _pie.cycles += 1; _pie.pie_insns += 1; _pie.vec_elems += 16;
}
static inline void pie_vzip_16(int qa, int qb) {
  uint16_t t[16], a[8], b[8];
  memcpy(a, _pie.q[qa], 16); memcpy(b, _pie.q[qb], 16);
  for (int i = 0; i < 8; i++) { t[2*i] = a[i]; t[2*i+1] = b[i]; }
  memcpy(_pie.q[qa], t, 16); memcpy(_pie.q[qb], t + 8, 16);
  _pie.cycles += 1; _pie.pie_insns += 1; _pie.vec_elems += 8;
}
static inline void pie_vunzip_8(int qa, int qb) {
  uint8_t t[32], u[32];
  memcpy(t, _pie.q[qa], 16); memcpy(t + 16, _pie.q[qb], 16);
  for (int i = 0; i < 16; i++) { u[i] = t[2*i]; u[16+i] = t[2*i+1]; }
  memcpy(_pie.q[qa], u, 16); memcpy(_pie.q[qb], u + 16, 16);
  _pie.cycles += 1; _pie.pie_insns += 1; _pie.vec_elems += 16;
}
static inline void pie_vunzip_16(int qa, int qb) {
  uint16_t t[16], u[16];
  memcpy(t, _pie.q[qa], 16); memcpy(t + 8, _pie.q[qb], 16);
  for (int i = 0; i < 8; i++) { u[i] = t[2*i]; u[8+i] = t[2*i+1]; }
  memcpy(_pie.q[qa], u, 16); memcpy(_pie.q[qb], u + 8, 16);
  _pie.cycles += 1; _pie.pie_insns += 1; _pie.vec_elems += 8;
}
// one word of a table, the index is a lane of 16 bits
static inline void pie_ldxq_32(int qd, int qs, const void *p, int to, int from) {
  uint16_t i;
  memcpy(&i, _pie.q[qs] + 2*from, 2);
  memcpy(_pie.q[qd] + 4*to, (const uint8_t*)((uintptr_t)p & ~(uintptr_t)3) + 4*(size_t)i, 4);
  _pie.cycles += 1; _pie.pie_insns += 1; _pie.vec_elems += 1;
}
static inline void pie_vzero(int qd) {
  memset(_pie.q[qd], 0, 16);
  _pie.cycles += 1; _pie.pie_insns += 1;
}
static inline void pie_ssai(int sh) {
  _pie.sar = sh;
  _pie.cycles += 1;
}
static inline void pie_andq(int qd, int qa, int qb) {
  for (int i = 0; i < 16; i++) _pie.q[qd][i] = _pie.q[qa][i] & _pie.q[qb][i];
  _pie.cycles += 1; _pie.pie_insns += 1; _pie.vec_elems += 16;
}
static inline void pie_orq(int qd, int qa, int qb) {
  for (int i = 0; i < 16; i++) _pie.q[qd][i] = _pie.q[qa][i] | _pie.q[qb][i];
  _pie.cycles += 1; _pie.pie_insns += 1; _pie.vec_elems += 16;
}
static inline void pie_xorq(int qd, int qa, int qb) {
  for (int i = 0; i < 16; i++) _pie.q[qd][i] = _pie.q[qa][i] ^ _pie.q[qb][i];
  _pie.cycles += 1; _pie.pie_insns += 1; _pie.vec_elems += 16;
}

// the upper and the lower half of the same products are counted once, and a shift is a product with 1 and no work
static inline void pie_product(int lane, const void *a, const void *b, int n) {
  static uint8_t last[32];
  uint8_t now[32], one[16] = {0};
  if (lane) return;
  memcpy(now, a, 16); memcpy(now + 16, b, 16);
  for (int i = 0; i < 16; i += 16/n) one[i] = 1;
  if (memcmp(now, last, 32) && memcmp(b, one, 16)) _pie.macs += n;
  memcpy(last, now, 32);
}
#define DEF_VBIN_S8(name, expr) \
static inline void pie_##name##_s8(int qd, int qa, int qb) { \
  int8_t a[16], b[16], d[16]; memcpy(a, _pie.q[qa], 16); memcpy(b, _pie.q[qb], 16); \
  for (int i = 0; i < 16; i++) { int32_t x = a[i], y = b[i]; d[i] = (int8_t)(expr); } \
  memcpy(_pie.q[qd], d, 16); _pie.cycles += 1; _pie.pie_insns += 1; _pie.vec_elems += 16; \
}
#define DEF_VBIN_U8(name, expr) \
static inline void pie_##name##_u8(int qd, int qa, int qb) { \
  uint8_t a[16], b[16], d[16]; memcpy(a, _pie.q[qa], 16); memcpy(b, _pie.q[qb], 16); \
  for (int i = 0; i < 16; i++) { uint32_t x = a[i], y = b[i]; d[i] = (uint8_t)(expr); } \
  memcpy(_pie.q[qd], d, 16); _pie.cycles += 1; _pie.pie_insns += 1; _pie.vec_elems += 16; \
}
#define DEF_VBIN_S16(name, expr) \
static inline void pie_##name##_s16(int qd, int qa, int qb) { \
  int16_t a[8], b[8], d[8]; memcpy(a, _pie.q[qa], 16); memcpy(b, _pie.q[qb], 16); \
  for (int i = 0; i < 8; i++) { int32_t x = a[i], y = b[i]; d[i] = (int16_t)(expr); } \
  memcpy(_pie.q[qd], d, 16); _pie.cycles += 1; _pie.pie_insns += 1; _pie.vec_elems += 8; \
}
#define DEF_VBIN_U16(name, expr) \
static inline void pie_##name##_u16(int qd, int qa, int qb) { \
  uint16_t a[8], b[8], d[8]; memcpy(a, _pie.q[qa], 16); memcpy(b, _pie.q[qb], 16); \
  for (int i = 0; i < 8; i++) { uint32_t x = a[i], y = b[i]; d[i] = (uint16_t)(expr); } \
  memcpy(_pie.q[qd], d, 16); _pie.cycles += 1; _pie.pie_insns += 1; _pie.vec_elems += 8; \
}
#define DEF_VBIN_S32(name, expr) \
static inline void pie_##name##_s32(int qd, int qa, int qb) { \
  int32_t a[4], b[4], d[4]; memcpy(a, _pie.q[qa], 16); memcpy(b, _pie.q[qb], 16); \
  for (int i = 0; i < 4; i++) { int64_t x = a[i], y = b[i]; d[i] = (int32_t)(expr); } \
  memcpy(_pie.q[qd], d, 16); _pie.cycles += 1; _pie.pie_insns += 1; _pie.vec_elems += 4; \
}

DEF_VBIN_S8(vadds, sat_s8(x + y))
DEF_VBIN_S8(vsubs, sat_s8(x - y))
DEF_VBIN_S8(vmul, (pie_product(i, a, b, 16), (x * y) >> _pie.sar))
DEF_VBIN_U8(vmul, (pie_product(i, a, b, 16), (x * y) >> _pie.sar))
DEF_VBIN_S8(vmin, (x < y ? x : y))
DEF_VBIN_S8(vmax, (x > y ? x : y))
DEF_VBIN_S8(vcmp_lt, (x < y ? -1 : 0))
DEF_VBIN_S8(vcmp_eq, (x == y ? -1 : 0))

DEF_VBIN_S16(vadds, sat_s16(x + y))
DEF_VBIN_S16(vsubs, sat_s16(x - y))
DEF_VBIN_S16(vmul, (pie_product(i, a, b, 8), (x * y) >> _pie.sar))
DEF_VBIN_U16(vmul, (pie_product(i, a, b, 8), (x * y) >> _pie.sar))
DEF_VBIN_S16(vmin, (x < y ? x : y))
DEF_VBIN_S16(vmax, (x > y ? x : y))
DEF_VBIN_S16(vcmp_lt, (x < y ? -1 : 0))
DEF_VBIN_S16(vcmp_eq, (x == y ? -1 : 0))

DEF_VBIN_S32(vadds, sat_s32(x + y))
DEF_VBIN_S32(vsubs, sat_s32(x - y))
DEF_VBIN_S32(vmin, (x < y ? x : y))
DEF_VBIN_S32(vmax, (x > y ? x : y))
DEF_VBIN_S32(vcmp_lt, (x < y ? -1 : 0))
DEF_VBIN_S32(vcmp_eq, (x == y ? -1 : 0))

static inline void pie_vsl_32(int qd, int qa) {
  int32_t a[4], d[4]; memcpy(a, _pie.q[qa], 16);
  for (int i = 0; i < 4; i++) d[i] = (int32_t)((uint32_t)a[i] << _pie.sar);
  memcpy(_pie.q[qd], d, 16); _pie.cycles += 1; _pie.pie_insns += 1; _pie.vec_elems += 4;
}
static inline void pie_vsr_32(int qd, int qa) {
  int32_t a[4], d[4]; memcpy(a, _pie.q[qa], 16);
  for (int i = 0; i < 4; i++) d[i] = a[i] >> _pie.sar;
  memcpy(_pie.q[qd], d, 16); _pie.cycles += 1; _pie.pie_insns += 1; _pie.vec_elems += 4;
}

static inline void pie_zero_accx(void) { _pie.accx = 0; _pie.cycles += 1; _pie.pie_insns += 1; }
static inline int32_t pie_rur_accx_0(void) { _pie.cycles += 1; return (int32_t)_pie.accx; }
static inline int32_t pie_rur_accx_1(void) { _pie.cycles += 1; return (int32_t)((_pie.accx >> 32) & 0xff); }
// products of a half vector: what is above it are zeros in both factors, they do not count as work
static inline int pie_macs(int qa, int qb, int n) {
  const uint64_t *a = (const uint64_t*)_pie.q[qa], *b = (const uint64_t*)_pie.q[qb];
  return a[1] == 0 && b[1] == 0 ? n/2 : n;
}
static inline void pie_vmulas_s8_accx(int qa, int qb) {
  int8_t a[16], b[16]; memcpy(a, _pie.q[qa], 16); memcpy(b, _pie.q[qb], 16);
  for (int i = 0; i < 16; i++) _pie.accx += (int64_t)a[i] * (int64_t)b[i];
  _pie.cycles += 1; _pie.macs += pie_macs(qa, qb, 16); _pie.pie_insns += 1;
}
static inline void pie_vmulas_u8_accx(int qa, int qb) {
  uint8_t a[16], b[16]; memcpy(a, _pie.q[qa], 16); memcpy(b, _pie.q[qb], 16);
  for (int i = 0; i < 16; i++) _pie.accx += (int64_t)a[i] * (int64_t)b[i];
  _pie.cycles += 1; _pie.macs += pie_macs(qa, qb, 16); _pie.pie_insns += 1;
}
static inline void pie_vmulas_s16_accx(int qa, int qb) {
  int16_t a[8], b[8]; memcpy(a, _pie.q[qa], 16); memcpy(b, _pie.q[qb], 16);
  for (int i = 0; i < 8; i++) _pie.accx += (int64_t)a[i] * (int64_t)b[i];
  _pie.cycles += 1; _pie.macs += pie_macs(qa, qb, 8); _pie.pie_insns += 1;
}
static inline void pie_vmulas_u16_accx(int qa, int qb) {
  uint16_t a[8], b[8]; memcpy(a, _pie.q[qa], 16); memcpy(b, _pie.q[qb], 16);
  for (int i = 0; i < 8; i++) _pie.accx += (int64_t)a[i] * (int64_t)b[i];
  _pie.cycles += 1; _pie.macs += pie_macs(qa, qb, 8); _pie.pie_insns += 1;
}

static inline void pie_zero_qacc(void) {
  memset(_pie.qacc_s8, 0, sizeof(_pie.qacc_s8));
  memset(_pie.qacc_s16, 0, sizeof(_pie.qacc_s16));
  _pie.cycles += 1; _pie.pie_insns += 1;
}
static inline void pie_vmulas_s8_qacc(int qa, int qb) {
  int8_t a[16], b[16]; memcpy(a, _pie.q[qa], 16); memcpy(b, _pie.q[qb], 16);
  for (int i = 0; i < 16; i++) _pie.qacc_s8[i] = sat_s20((int64_t)_pie.qacc_s8[i] + (int64_t)a[i] * (int64_t)b[i]);
  _pie.qacc_is_s16 = 0;
  _pie.cycles += 1; _pie.macs += pie_macs(qa, qb, 16); _pie.pie_insns += 1;
}
static inline void pie_vsmulas_s8_qacc(int qv, int qs, int sel) {
  int8_t v[16], s[16]; memcpy(v, _pie.q[qv], 16); memcpy(s, _pie.q[qs], 16);
  int64_t sv = (int64_t)s[sel];
  for (int i = 0; i < 16; i++) _pie.qacc_s8[i] = sat_s20((int64_t)_pie.qacc_s8[i] + (int64_t)v[i] * sv);
  _pie.qacc_is_s16 = 0;
  _pie.cycles += 1; _pie.macs += 16; _pie.pie_insns += 1;
}
static inline void pie_vsmulas_s16_qacc(int qv, int qs, int sel) {
  int16_t v[8], s[8]; memcpy(v, _pie.q[qv], 16); memcpy(s, _pie.q[qs], 16);
  int64_t sv = (int64_t)s[sel];
  for (int i = 0; i < 8; i++) _pie.qacc_s16[i] = sat_s40(_pie.qacc_s16[i] + (int64_t)v[i] * sv);
  _pie.qacc_is_s16 = 1;
  _pie.cycles += 1; _pie.macs += 8; _pie.pie_insns += 1;
}
static inline void pie_vmulas_s16_qacc(int qa, int qb) {
  int16_t a[8], b[8]; memcpy(a, _pie.q[qa], 16); memcpy(b, _pie.q[qb], 16);
  for (int i = 0; i < 8; i++) _pie.qacc_s16[i] = sat_s40(_pie.qacc_s16[i] + (int64_t)a[i] * (int64_t)b[i]);
  _pie.qacc_is_s16 = 1;
  _pie.cycles += 1; _pie.macs += pie_macs(qa, qb, 8); _pie.pie_insns += 1;
}
// QACC has the shifted numbers afterwards
static inline void pie_srcmb_s8(int qd, int sh) {
  int8_t d[16];
  for (int i = 0; i < 16; i++) d[i] = (int8_t)sat_s8((int32_t)(_pie.qacc_s8[i] >>= sh));
  memcpy(_pie.q[qd], d, 16); _pie.cycles += 1; _pie.pie_insns += 1; _pie.vec_elems += 16;
}
static inline void pie_srcmb_s16(int qd, int sh) {
  int16_t d[8];
  for (int i = 0; i < 8; i++) d[i] = (int16_t)sat_s16(sat_s32(_pie.qacc_s16[i] >>= sh));
  memcpy(_pie.q[qd], d, 16); _pie.cycles += 1; _pie.pie_insns += 1; _pie.vec_elems += 8;
}
// QACC in memory: two halves, each has its lanes one after the other in 160 bits
static uint32_t _raw[2][5];
static inline void pie_pack(void) {
  memset(_raw, 0, sizeof(_raw));
  for (int i = 0, n = _pie.qacc_is_s16 ? 4 : 8, bits = 160/n; i < 2*n; i++) for (int b = 0; b < bits; b++) {
    int64_t v = _pie.qacc_is_s16 ? _pie.qacc_s16[i] : _pie.qacc_s8[i];
    _raw[i/n][(i%n*bits + b) / 32] |= (uint32_t)((v >> b) & 1) << ((i%n*bits + b) % 32);
  }
}
static inline void pie_unpack(void) {
  for (int n = 4; n <= 8; n += 4) for (int i = 0, bits = 160/n; i < 2*n; i++) {
    uint64_t v = 0;
    for (int b = 0; b < bits; b++) v |= (uint64_t)((_raw[i/n][(i%n*bits + b) / 32] >> ((i%n*bits + b) % 32)) & 1) << b;
    int64_t sv = (int64_t)(v << (64-bits)) >> (64-bits);
    if (n == 4) _pie.qacc_s16[i] = sv; else _pie.qacc_s8[i] = (int32_t)sv;
  }
}
// one of the four parts, the lower 128 bits of a half or the upper 32
static inline void pie_st_qacc(int h, int up, void *p) {
  pie_pack();
  memcpy((void*)((uintptr_t)p & ~(uintptr_t)(up ? 3 : 15)), &_raw[h][up ? 4 : 0], up ? 4 : 16);
  _pie.cycles += 1; _pie.pie_insns += 1;
}
static inline void pie_ld_qacc(int h, int up, const void *p) {
  pie_pack();
  memcpy(&_raw[h][up ? 4 : 0], (const void*)((uintptr_t)p & ~(uintptr_t)(up ? 3 : 15)), up ? 4 : 16);
  pie_unpack();
  _pie.cycles += 1; _pie.pie_insns += 1;
}
static inline void pie_wur_accx_0(uint32_t v) { _pie.accx = (_pie.accx >> 32 << 32) | v; _pie.cycles += 1; }
static inline void pie_wur_accx_1(uint32_t v) { _pie.accx = ((int64_t)(int8_t)v << 32) | (uint32_t)_pie.accx; _pie.cycles += 1; }

// 16 bytes from any address: two aligned loads, the first one keeps how far the address is from one
static int _usar;
static inline void pie_usar(int qd, const void *p) { _usar = (uintptr_t)p & 15; pie_vld(qd, p); _pie.vld_u_insns += 1; }
static inline void pie_src(int qd, int qa, int qb) {
  uint8_t t[32]; memcpy(t, _pie.q[qa], 16); memcpy(t + 16, _pie.q[qb], 16); memcpy(_pie.q[qd], t + _usar, 16);
  _pie.cycles += 1; _pie.pie_insns += 1;
}
static inline void pie_movi_32(int qd, uint32_t v, int i) { memcpy(_pie.q[qd] + 4*i, &v, 4); _pie.cycles += 1; _pie.pie_insns += 1; }
static inline int pie_to_int(float x) { return x != x || x >= 2147483648.0f ? 2147483647 : x < -2147483648.0f ? -2147483647-1 : (int)x; }
"""

def _split(s:str, sep:str) -> list[str]:
  """the parts of an asm statement: not at a separator in a string or in parentheses"""
  ret, depth, quoted, i = [""], 0, False, 0
  while i < len(s):
    c = s[i]
    if quoted and c == "\\": c, i = s[i:i+2], i+1
    elif c == '"': quoted = not quoted
    elif not quoted: depth += (c in "([{") - (c in ")]}")
    if c == sep and depth == 0 and not quoted: ret.append("")
    else: ret[-1] += c
    i += 1
  return [x.strip() for x in ret]

def _instruction(line:str) -> str:
  op, _, rest = line.partition(" ")
  a = [re.sub(r"^q(\d)$", r"\1", x) for x in _split(rest, ",")] if rest else []
  def put(to:str, val:str) -> str: return f"{to} = (uintptr_t)({val});"
  def moved(ptr:str, by:str) -> str: return " " + put(ptr, f"(const char*){ptr} + ({by})")
  if op == "loopgtz": return f"for (int _n = (int){a[0]}; _n > 0; _n--) {{"
  if op == "beqz": return f"_pie.cycles += 1; if ({a[0]}) {{"
  if op in {"1:", "2:"}: return "}"
  if op == "nop": return ""
  if op in {"addi", "addmi", "add", "addi.n", "add.n"}: return put(a[0], f"(uintptr_t){a[1]} + (intptr_t)({a[2]})") + " _pie.cycles += 1;"
  if op == "ssai": return f"pie_ssai({a[0]});"
  if op in {"l8ui", "l32i"}: return put(a[0], f"*({'uint8_t' if op == 'l8ui' else 'uint32_t'}*)((char*){a[1]} + {a[2]})") + " _pie.cycles += 1;"
  if op in {"s8i", "s32i"}: return f"*({'uint8_t' if op == 's8i' else 'uint32_t'}*)((char*){a[1]} + {a[2]}) = (uint32_t)(uintptr_t){a[0]}; _pie.cycles += 1;"
  if op in {"floor.s", "round.s"}: return put(a[0], f"pie_to_int({'floorf' if op == 'floor.s' else 'nearbyintf'}({a[1]}))")
  if op == "clamps": return f"{{ int _h = (1 << {a[2]}) - 1, _x = (int){a[1]}; {a[0]} = (uintptr_t)(_x > _h ? _h : _x < -_h-1 ? -_h-1 : _x); }}"
  if op.startswith("rur.accx"): return put(a[0], f"pie_rur_accx_{op[-1]}()")
  if op.startswith("wur.accx"): return f"pie_wur_accx_{op[-1]}((uint32_t)(uintptr_t){a[0]});"
  assert op.startswith("ee."), line
  name = [*op[3:].split("."), ""]
  if "ld" in name[1:]:  # an instruction that also loads 16 bytes
    load, by, regs = a[0], "16" if name[-2] == "incp" else a[2], a[2 if name[-2] == "incp" else 3:]
    return _instruction(" ".join([op[:op.index(".ld.")], ", ".join(regs)])) + f" pie_vld({load}, (void*){a[1]});{moved(a[1], by)}" + \
      " _pie.cycles -= 1; _pie.pie_insns -= 1; _pie.fused_insns += 1;"
  if name[1].startswith("qacc_"): return f"pie_{name[0]}_qacc({int(name[1][-1] == 'h')}, {int(name[2] == 'h')}, (void*){a[0]});{moved(*a)}"
  if op == "ee.ld.128.usar.ip": return f"pie_usar({a[0]}, (void*){a[1]});{moved(*a[1:])}"
  if name[0] in {"vld", "vst"}: return f"pie_{name[0]}{'' if name[1] == '128' else '_' + name[1]}({a[0]}, (void*){a[1]});{moved(*a[1:])}"
  if name[0] == "vldbc": return f"pie_vldbc_{name[1]}({a[0]}, (void*){a[1]});{moved(*a[1:])}"
  if op == "ee.ldxq.32": return f"pie_ldxq_32({a[0]}, {a[1]}, (void*){a[2]}, {a[3]}, {a[4]});"
  if op == "ee.src.q": return f"pie_src({', '.join(a)});"
  if op == "ee.movi.32.q": return f"pie_movi_32({a[0]}, (uint32_t)(uintptr_t){a[1]}, {a[2]});"
  if name[0] == "srcmb": return f"pie_srcmb_{name[1]}({a[0]}, (int)(intptr_t){a[1]});"
  return f"pie_{'_'.join({'zero': 'vzero'}.get(x, x) if op == 'ee.zero.q' else x for x in name if x and x != 'q')}({', '.join(a)});"

def _statement(asm:str) -> str:
  """an asm statement as a block of C: each of its operands is a variable there, each line of the text a statement"""
  text, outs, ins, *_ = [*_split(asm, ":"), "", ""]
  names, before, after = dict[str, str](), [], []
  for i, x in enumerate(x for part in (outs, ins) if part for x in _split(part, ",")):
    m = re.fullmatch(r'(?:\[(\w+)\]\s*)?"([^"]*)"\s*\((.*)\)', x, re.S)
    names["%" + str(i)] = names[f"%[{m[1]}]"] = v = f"_o{i}"
    if "m" in m[2]: continue
    ctype = "float" if "f" in m[2] else "uintptr_t"  # a register of the chip has no type, one of the host is as large as a pointer
    before.append(f"{ctype} {v};" if m[2][0] == "=" else f"{ctype} {v} = ({ctype})({m[3]});")
    if m[2][0] in "=+": after.append(f"{m[3]} = (__typeof__({m[3]})){v};")
  lines = "".join(ast.literal_eval(f'"{x}"') for x in re.findall(r'"((?:[^"\\]|\\.)*)"', text)).split("\n")
  body = [_instruction(re.sub(r"%\d+|%\[\w+\]", lambda m: names[m[0]], x.strip())) for x in lines if x.strip()]
  return "{ " + " ".join([*before, *body, *after]) + " }"

def translate_asm_to_c(src: str) -> str:
  """Translate ESP32-S3 PIE inline assembly blocks in generated C kernel to bit-exact host C."""
  src = src.replace("static __attribute__((noinline)) void ", "void ")  # the kernel is called from outside
  # Host x86_64 clang emits movdqa for aligned(16) vector typedefs, which SIGSEGVs on unaligned offsets (e.g. odd row strides)
  src = re.sub(r'__attribute__\(\(aligned\(\d+\),vector_size\(', '__attribute__((aligned(1),vector_size(', src)
  src = re.sub(r"(_p\d+ \+= -?\d+;)", r"\1 _pie.cycles += 1;", src)
  ret, at = "", 0
  for m in re.finditer(r"__asm__\s*(?:volatile)?\s*\(", src):
    end, depth, quoted = m.end(), 1, False
    while depth:
      if src[end] == "\\": end += 1
      elif src[end] == '"': quoted = not quoted
      elif not quoted: depth += (src[end] == "(") - (src[end] == ")")
      end += 1
    ret, at = ret + src[at:m.start()] + _statement(src[m.end():end-1]), end + 1
  return PIE_RUNTIME_H + "\n" + ret + src[at:]

def compile_and_run_kernel_v2(c_src: str, fn_name: str, args: list, global_size_x: int | None = None) -> dict:
  """Compile translated PIE kernel with Apple clang and execute with exact kernel args (buffers + int scalars)."""
  host_c = translate_asm_to_c(c_src)
  with tempfile.TemporaryDirectory() as td:
    c_path = os.path.join(td, "k.c")
    so_path = os.path.join(td, "k.dylib")
    with open(c_path, "w") as f: f.write(host_c)
    r = subprocess.run(["clang", "-O2", "-shared", "-fPIC", c_path, "-o", so_path], capture_output=True, text=True)
    if r.returncode != 0:
      raise RuntimeError(f"clang failed:\n{r.stderr}\n--- C ---\n{host_c}")
    lib = ctypes.CDLL(so_path)
    lib.pie_reset_stats()
    fn = getattr(lib, fn_name)
    argtypes, call_vals = [], []
    for a in args:
      if isinstance(a, np.ndarray):
        argtypes.append(ctypes.c_void_p)
        call_vals.append(a.ctypes.data_as(ctypes.c_void_p))
      elif isinstance(a, (int, np.integer)):
        argtypes.append(ctypes.c_int)
        call_vals.append(int(a))
      else:
        raise TypeError(f"unsupported kernel arg type: {type(a)}")
    if "const int __turn" in c_src:
      argtypes.append(ctypes.c_int)
      call_vals.append(0)
    m_gidx = re.search(r"int gidx0 = __gidx0; /\* (\d+) \*/", c_src)
    if "const int __gidx0" in c_src:
      g_sz = global_size_x if global_size_x is not None else (int(m_gidx.group(1)) if m_gidx else 2)
      fn.argtypes = argtypes + [ctypes.c_int]
      for g in range(g_sz):
        fn(*call_vals, g)
    else:
      fn.argtypes = argtypes
      fn(*call_vals)
    cyc, macs, insns, fused, vld_u, vec_elems, vst_bytes = (ctypes.c_uint64() for _ in range(7))
    lib.pie_get_stats_v2(ctypes.byref(cyc), ctypes.byref(macs), ctypes.byref(insns), ctypes.byref(fused),
                         ctypes.byref(vld_u), ctypes.byref(vec_elems), ctypes.byref(vst_bytes))
    return dict(cycles=int(cyc.value), macs=int(macs.value), pie_insns=int(insns.value),
                fused=int(fused.value), vld_u=int(vld_u.value),
                vec_elems=int(vec_elems.value), vst_bytes=int(vst_bytes.value))

def compile_and_run_kernel(c_src: str, fn_name: str, out_arr: np.ndarray, *in_arrs: np.ndarray):
  """Compile translated PIE kernel with Apple clang and execute on real NumPy arrays."""
  st = compile_and_run_kernel_v2(c_src, fn_name, [out_arr, *in_arrs])
  return st["cycles"], st["macs"], st["pie_insns"], st["fused"], st["vld_u"]

if __name__ == "__main__":
  from tinygrad import Tensor, dtypes
  from tinygrad.renderer.esp32s3 import ESP32S3Renderer

  rendered = []
  _orig = ESP32S3Renderer.render
  def _cap(self, uops):
    s = _orig(self, uops)
    rendered.append(s)
    return s
  ESP32S3Renderer.render = _cap

  rng = np.random.default_rng(42)

  def verify_single_kernel(name, np_inputs, tg_fn, np_ref_fn, out_dtype):
    rendered.clear()
    tg_inputs = [Tensor.empty(*a.shape, dtype={np.int8: dtypes.int8, np.uint8: dtypes.uint8, np.int16: dtypes.int16, np.uint16: dtypes.uint16, np.int32: dtypes.int32, np.float32: dtypes.float32}[a.dtype.type]) for a in np_inputs]
    out_t = tg_fn(*tg_inputs)
    out_t.realize()
    assert len(rendered) == 1, f"{name}: expected 1 kernel, got {len(rendered)}"
    src = rendered[0]
    m = re.search(r"static __attribute__\(\(noinline\)\) void (\w+)\(([^)]*)\)", src)
    assert m, f"{name}: could not parse kernel signature"
    fn_name = m.group(1)
    # Match tinygrad's parameter order (data0 is output, data1.. are inputs in order of first appearance)
    ref = np_ref_fn(*np_inputs).astype(out_dtype)
    out = np.zeros_like(ref)
    # Check parameter count
    params = [p.strip() for p in m.group(2).split(",")]
    assert len(params) == 1 + len(np_inputs), f"{name}: param mismatch {params} vs {len(np_inputs)} inputs"
    cyc, macs, insns, fused, _vld_u = compile_and_run_kernel(src, fn_name, out, *np_inputs)
    if not np.array_equal(out, ref):
      diff = np.abs(out.astype(np.int64) - ref.astype(np.int64)).max()
      raise AssertionError(f"FAIL {name}: max_diff={diff}\nout[:8]={out.ravel()[:8]}\nref[:8]={ref.ravel()[:8]}")
    mac_rate = f"{macs/cyc:5.2f} MAC/cyc" if (macs and cyc) else "    -        "
    print(f"PASS {name:<24s} | PIE_cyc={cyc:6d} | insns={insns:5d} (fused={fused:4d}) | {mac_rate}")

  # 1. ReLU i8
  x = rng.integers(-128, 128, size=(128,), dtype=np.int8)
  verify_single_kernel("relu_i8", [x], lambda a: a.maximum(0), lambda a: np.maximum(a, 0), np.int8)

  # 2. Wrapping mul i8
  a = rng.integers(-128, 128, size=(128,), dtype=np.int8)
  b = rng.integers(-128, 128, size=(128,), dtype=np.int8)
  verify_single_kernel("mul_wrap_i8", [a, b], lambda x, y: x * y, lambda x, y: (x.astype(np.int16)*y.astype(np.int16)).astype(np.int8), np.int8)

  # 3. Saturating add i8
  verify_single_kernel("sat_add_i8", [a, b], lambda x, y: (x.cast(dtypes.int32) + y.cast(dtypes.int32)).clip(-128, 127).cast(dtypes.int8),
                       lambda x, y: np.clip(x.astype(np.int32) + y.astype(np.int32), -128, 127).astype(np.int8), np.int8)

  # 4. Min i16
  a16 = rng.integers(-32768, 32768, size=(64,), dtype=np.int16)
  b16 = rng.integers(-32768, 32768, size=(64,), dtype=np.int16)
  verify_single_kernel("min_i16", [a16, b16], lambda x, y: x.minimum(y), lambda x, y: np.minimum(x, y), np.int16)

  # 5. General WHERE(a < b, c, d) i8
  c = rng.integers(-128, 128, size=(128,), dtype=np.int8)
  d = rng.integers(-128, 128, size=(128,), dtype=np.int8)
  verify_single_kernel("where_lt_i8", [a, b, c, d], lambda x, y, u, v: (x < y).where(u, v),
                       lambda x, y, u, v: np.where(x < y, u, v), np.int8)

  # 6. Shift i32 (4-lane SIMD)
  a32 = rng.integers(-100000, 100000, size=(64,), dtype=np.int32)
  verify_single_kernel("shr_i32", [a32], lambda x: x >> 5, lambda x: x >> 5, np.int32)

  # 7. MatMul (16, 64) @ (32, 64)^T int8 -> int32 (ACCX)
  A = rng.integers(-128, 128, size=(16, 64), dtype=np.int8)
  W = rng.integers(-128, 128, size=(32, 64), dtype=np.int8)
  verify_single_kernel("matmul_i8_16x32x64", [A, W],
                       lambda x, w: (x.cast(dtypes.int32).unsqueeze(1) * w.cast(dtypes.int32).unsqueeze(0)).sum(-1),
                       lambda x, w: x.astype(np.int32) @ w.astype(np.int32).T, np.int32)

  # 8. MatMul (8, 64) @ (16, 64)^T int16 -> int32 (ACCX s16)
  A16 = rng.integers(-1000, 1000, size=(8, 64), dtype=np.int16)
  W16 = rng.integers(-1000, 1000, size=(16, 64), dtype=np.int16)
  verify_single_kernel("matmul_i16_8x16x64", [A16, W16],
                       lambda x, w: (x.cast(dtypes.int32).unsqueeze(1) * w.cast(dtypes.int32).unsqueeze(0)).sum(-1),
                       lambda x, w: x.astype(np.int32) @ w.astype(np.int32).T, np.int32)

  # 9. MatMul (8, 64) @ (16, 64)^T uint8 -> int32 (ACCX u8)
  Au8 = rng.integers(0, 256, size=(8, 64), dtype=np.uint8)
  Wu8 = rng.integers(0, 256, size=(16, 64), dtype=np.uint8)
  verify_single_kernel("matmul_u8_8x16x64", [Au8, Wu8],
                       lambda x, w: (x.cast(dtypes.int32).unsqueeze(1) * w.cast(dtypes.int32).unsqueeze(0)).sum(-1),
                       lambda x, w: x.astype(np.int32) @ w.astype(np.int32).T, np.int32)

  # 10. MatMul + bias + shift + ReLU + clip -> int8 (fuses AREAD with arbitrary epilogue!)
  bias = rng.integers(-500, 500, size=(32,), dtype=np.int32)
  verify_single_kernel("linear_i8_relu_requant", [A, W, bias],
                       lambda x, w, bi: (((x.cast(dtypes.int32).unsqueeze(1) * w.cast(dtypes.int32).unsqueeze(0)).sum(-1) + bi) >> 7).maximum(0).clip(-128, 127).cast(dtypes.int8),
                       lambda x, w, bi: np.clip(np.maximum(((x.astype(np.int32) @ w.astype(np.int32).T) + bi) >> 7, 0), -128, 127).astype(np.int8), np.int8)

  # 11. Depthwise Conv2d 3x3 NHWC int8 -> int32 (QACC + weight hoisting + .ld.ip fusion!)
  X_dw = rng.integers(-128, 128, size=(1, 8, 8, 32), dtype=np.int8)
  W_dw = rng.integers(-128, 128, size=(3, 3, 32), dtype=np.int8)
  def ref_dwconv(x, w):
    N, H, W_, C = x.shape
    kh, kw, _ = w.shape
    oh, ow = H - kh + 1, W_ - kw + 1
    out = np.zeros((N, oh, ow, C), dtype=np.int32)
    for dy in range(kh):
      for dx in range(kw):
        out += x[:, dy:dy+oh, dx:dx+ow, :].astype(np.int32) * w[dy, dx, :].astype(np.int32)
    return out
  verify_single_kernel("dwconv_3x3_nhwc_i8", [X_dw, W_dw],
                       lambda x, w: x.permute(0, 3, 1, 2).cast(dtypes.int32).conv2d(w.permute(2, 0, 1).unsqueeze(1).cast(dtypes.int32), groups=32).permute(0, 2, 3, 1).contiguous(),
                       ref_dwconv, np.int32)

  # 12. Depthwise Conv2d 5x5 NHWC int8 -> int32 (25 taps <= 31 -> QACC!)
  W_dw5 = rng.integers(-128, 128, size=(5, 5, 32), dtype=np.int8)
  verify_single_kernel("dwconv_5x5_nhwc_i8", [X_dw, W_dw5],
                       lambda x, w: x.permute(0, 3, 1, 2).cast(dtypes.int32).conv2d(w.permute(2, 0, 1).unsqueeze(1).cast(dtypes.int32), groups=32).permute(0, 2, 3, 1).contiguous(),
                       ref_dwconv, np.int32)

  # 13. Standard Conv2d 3x3 NHWC (1, 8, 8, 16) * (32, 3, 3, 16) -> (1, 6, 6, 32) (unseen model pattern -> ACCX!)
  X_c = rng.integers(-128, 128, size=(1, 8, 8, 16), dtype=np.int8)
  W_c = rng.integers(-128, 128, size=(32, 3, 3, 16), dtype=np.int8)
  def ref_conv3x3(x, w):
    N, H, W_, Cin = x.shape
    Cout, kh, kw, _ = w.shape
    oh, ow = H - kh + 1, W_ - kw + 1
    out = np.zeros((N, oh, ow, Cout), dtype=np.int32)
    for dy in range(kh):
      for dx in range(kw):
        out += np.einsum("nhwc,oc->nhwo", x[:, dy:dy+oh, dx:dx+ow, :].astype(np.int32), w[:, dy, dx, :].astype(np.int32))
    return out
  verify_single_kernel("conv2d_3x3_nhwc_i8", [X_c, W_c],
                       lambda x, w: x.permute(0, 3, 1, 2).cast(dtypes.int32).conv2d(w.permute(0, 3, 1, 2).cast(dtypes.int32)).permute(0, 2, 3, 1).contiguous(),
                       ref_conv3x3, np.int32)

  # 14. MaxPool2d 3x3 NHWC int8 (ee.vmax.s8 + fused ld.incp!)
  def ref_maxpool3x3(x):
    N, H, W_, C = x.shape
    oh, ow = H - 2, W_ - 2
    out = np.full((N, oh, ow, C), -128, dtype=np.int8)
    for dy in range(3):
      for dx in range(3):
        out = np.maximum(out, x[:, dy:dy+oh, dx:dx+ow, :])
    return out
  verify_single_kernel("maxpool_3x3_nhwc_i8", [X_dw],
                       lambda x: x.permute(0, 3, 1, 2).max_pool2d(kernel_size=3, stride=1).permute(0, 2, 3, 1).contiguous(),
                       ref_maxpool3x3, np.int8)

  # 15. Multi-Head Attention Q @ K^T (4, 16, 32) @ (4, 16, 32)^T int8 -> int32 (unseen transformer op!)
  Q_t = rng.integers(-128, 128, size=(4, 16, 32), dtype=np.int8)
  K_t = rng.integers(-128, 128, size=(4, 16, 32), dtype=np.int8)
  verify_single_kernel("attention_qk_4x16x32", [Q_t, K_t],
                       lambda q, k: (q.cast(dtypes.int32).unsqueeze(2) * k.cast(dtypes.int32).unsqueeze(1)).sum(-1),
                       lambda q, k: np.einsum("hqd,hkd->hqk", q.astype(np.int32), k.astype(np.int32)), np.int32)

  # 16. Multi-Head Attention Attn @ V (4, 16, 32) @ (4, 32, 16) int8 -> int32 (untransposed B -> Chunked QACC + VSMULAS!)
  P_t = rng.integers(-128, 128, size=(4, 16, 32), dtype=np.int8)
  V_t = rng.integers(-128, 128, size=(4, 32, 16), dtype=np.int8)
  verify_single_kernel("attention_av_4x16x32", [P_t, V_t],
                       lambda p, v: (p.cast(dtypes.int32) @ v.cast(dtypes.int32)),
                       lambda p, v: np.einsum("hqk,hkd->hqd", p.astype(np.int32), v.astype(np.int32)), np.int32)

  # 17. Untransposed MatMul int16 (8, 64) @ (64, 16) -> int32 (Direct 40-bit QACC + VSMULAS!)
  A16u = rng.integers(-512, 512, size=(8, 64), dtype=np.int16)
  B16u = rng.integers(-512, 512, size=(64, 16), dtype=np.int16)
  verify_single_kernel("matmul_i16_untrans_8x16x64", [A16u, B16u],
                       lambda a, b: (a.cast(dtypes.int32) @ b.cast(dtypes.int32)),
                       lambda a, b: a.astype(np.int32) @ b.astype(np.int32), np.int32)
