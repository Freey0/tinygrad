"""
Bit-exact host C emulator and cycle counter for ESP32-S3 Xtensa PIE inline assembly.
Translates generated ESP32S3Renderer C+asm kernels into standard C, compiles with Apple clang,
executes on real NumPy buffers, and verifies bit-exact numerical equivalence against tinygrad CPU / NumPy
while counting real ESP32-S3 PIE hardware cycles.
"""
import ctypes, os, re, subprocess, tempfile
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
static inline void pie_vld_lu(int qd, const void *p) {
  // the upper half is not what a program may use, so it gets a value that is seen
  memset(_pie.q[qd], 0x5a, 16); memcpy(_pie.q[qd], p, 8);
  _pie.cycles += 4; _pie.pie_insns += 4;
}
static inline void pie_clear_h(int qd) {
  memset((char*)_pie.q[qd] + 8, 0, 8);
  _pie.cycles += 2; _pie.pie_insns += 2;
}
static inline void pie_vld_l(int qd, const void *p) {
  memcpy(_pie.q[qd], (const void*)(((uintptr_t)p) & ~(uintptr_t)7), 8);
  _pie.cycles += 1; _pie.pie_insns += 1;
}
static inline void pie_vld_u_n(int qd, const void *p, int n) {
  memset(_pie.q[qd], 0x5a, 16); memcpy(_pie.q[qd], p, (size_t)n);
  _pie.cycles += 3; _pie.pie_insns += 3; _pie.vld_u_insns += 1;
}
static inline void pie_vld_u(int qd, const void *p) { pie_vld_u_n(qd, p, 16); }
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
static inline void pie_wur_accx(uint32_t lo, int32_t hi) {
  _pie.accx = ((int64_t)(int8_t)hi << 32) | (uint64_t)lo; _pie.cycles += 2;
}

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
static inline void pie_st_qacc(unsigned int *qbuf) {
  memset(qbuf, 0, 64);
  if (!_pie.qacc_is_s16) {
    for (int h = 0; h < 2; h++) {
      unsigned int *w = qbuf + h * 8;
      for (int k = 0; k < 8; k++) {
        uint32_t v = ((uint32_t)_pie.qacc_s8[h*8 + k]) & 0xFFFFFu;
        int b = k * 20, wi = b >> 5, bi = b & 31;
        w[wi] |= (v << bi);
        if (bi > 12) w[wi + 1] |= (v >> (32 - bi));
      }
    }
  } else {
    for (int h = 0; h < 2; h++) {
      unsigned int *w = qbuf + h * 8;
      for (int k = 0; k < 4; k++) {
        uint64_t v = ((uint64_t)_pie.qacc_s16[h*4 + k]) & 0xFFFFFFFFFFULL;
        int b = k * 40, wi = b >> 5, bi = b & 31;
        w[wi] |= (uint32_t)(v << bi);
        if (bi == 0) { w[wi + 1] |= (uint32_t)(v >> 32); }
        else {
          w[wi + 1] |= (uint32_t)(v >> (32 - bi));
          if (bi > 24) w[wi + 2] |= (uint32_t)(v >> (64 - bi));
        }
      }
    }
  }
  _pie.cycles += 4; _pie.pie_insns += 4;
}
static inline void pie_ld_qacc(const unsigned int *qbuf) {
  for (int h = 0; h < 2; h++) {
    unsigned int w[5] = { qbuf[h*4+0], qbuf[h*4+1], qbuf[h*4+2], qbuf[h*4+3], qbuf[8+h] };
    for (int k = 0; k < 8; k++) {
      int b = k * 20, wi = b >> 5, bi = b & 31;
      uint32_t v = (w[wi] >> bi) | (bi > 12 ? (w[wi + 1] << (32 - bi)) : 0);
      _pie.qacc_s8[h*8 + k] = ((int32_t)(v << 12)) >> 12;
    }
    for (int k = 0; k < 4; k++) {
      int b = k * 40, wi = b >> 5, bi = b & 31;
      uint64_t lo = (w[wi] >> bi) | (bi > 0 ? ((uint64_t)w[wi + 1] << (32 - bi)) : 0);
      uint64_t hi = (bi == 0) ? w[wi + 1] : (bi > 24 ? (w[wi + 2] << (32 - bi)) | (w[wi + 1] >> bi) : (w[wi + 1] >> bi));
      uint64_t v = (lo & 0xffffffffULL) | ((hi & 0xffULL) << 32);
      _pie.qacc_s16[h*4 + k] = ((int64_t)(v << 24)) >> 24;
    }
  }
  _pie.cycles += 4; _pie.pie_insns += 4;
}
static inline void pie_st_qacc_10(unsigned int *qbuf) {
  unsigned int q16[16]; pie_st_qacc(q16);
  for (int i = 0; i < 4; i++) { qbuf[i] = q16[i]; qbuf[4+i] = q16[8+i]; }
  qbuf[8] = q16[4]; qbuf[9] = q16[12];
}
"""

def translate_asm_to_c(src: str) -> str:
  """Translate ESP32-S3 PIE inline assembly blocks in generated C kernel to bit-exact host C."""
  # Export kernel symbol (remove static __attribute__((noinline)))
  src = src.replace("static __attribute__((noinline)) void ", "void ")
  # Host x86_64 clang emits movdqa for aligned(16) vector typedefs, which SIGSEGVs on unaligned offsets (e.g. odd row strides)
  src = re.sub(r'__attribute__\(\(aligned\(\d+\),vector_size\(', '__attribute__((aligned(1),vector_size(', src)

  # a loop that the hardware counts is a loop in C, with a statement for each of its instructions
  def _repl_loop(m):
    ret = []
    for line in re.findall(r'"([^"]*)\\n"', m[1]):
      if (at:=re.search(r"%\[(_p\d+)\]", line)) is None: ret.append(f'__asm__ volatile("{line}" :  : );')
      elif line.startswith("add"): ret.append(f"{at[1]} += {line.split(', ')[-1]};")
      elif ".ld.incp" in line:
        ret.append(f'__asm__ volatile("{line.replace(at[0], "%[p]")}" : [p]"+r"({at[1]}) : "m"(*(const char(*)[16]){at[1]}));')
      else:
        size = 8 if ".64." in line else int(b[1])//8 if (b:=re.search(r"vldbc\.(\d+)", line)) else 16
        ret.append(f'__asm__ volatile("{line.replace(at[0], "%0")}" : "+r"({at[1]}) : ' +
                   (' : "memory");' if ".vst." in line else f'"m"(*(const char(*)[{size}])({at[1]})));'))
    return f"for (int _n = {m[2]}; _n > 0; _n--) {{\n" + "\n".join(ret) + "\n}"
  src = re.sub(r'__asm__ volatile\("loopgtz %\[n\], 1f\\n"\n(.*?)"1:" : [^\n]*? : \[n\]"r"\(([^\n]*)\) : "memory"\);', _repl_loop, src, flags=re.S)

  # a load of half a vector, after the rest of the register was set to 0
  src = re.sub(r'__asm__ volatile\("ee\.zero\.q q(\d+)\\n(ee\.vld\.l\.64)', r'pie_vzero(\1); __asm__ volatile("\2', src)

  # 0. an instruction that moves its pointer is the one that does not, and an addition
  src = re.sub(r'__asm__ volatile\("([^"]*%0, )(-?\d+)([^"]*)" : "\+r"\((_p\d+)\) : (?:("m"[^;]*)| : "memory")\);', lambda m:
    f'__asm__ volatile("{m[1]}0{m[3]}" :  : "r"({m[4]})' + (f', {m[5]}' if m[5] else ' : "memory"') + f'); {m[4]} += {m[2]};', src)
  src = re.sub(r'__asm__ volatile\("([^"]*usar[^"]*%\[p\], )(-?\d+)([^"]*)" : \[e\]"=&r"\(_e\), \[p\]"\+&r"\((_p\d+)\) : "m"\(\*\(const char\(\*\)\[16\]\)\4\)\);',
    r'const void *_p = \4; __asm__ volatile("\g<1>0\3" : [e]"=&r"(_e) : [p]"r"(_p), "m"(*(const char(*)[16])_p)); \4 += \2;', src)
  src = re.sub(r'(__asm__ volatile\("[^"]*\.ld\.incp [^"]*" : \[p\]"\+r"\()(_p\d+)(\) : "m"\(\*\(const char\(\*\)\[16\]\))\2\)\);',
    r'{ const void *_p = \2; \1_p\3_p)); \2 += 16; }', src)

  # 1. Replace QACC store/load blocks
  src = re.sub(
    r'__asm__ volatile\("ee\.st\.qacc_l\.l\.128\.ip %0, 16\\nee\.st\.qacc_l\.h\.32\.ip %0, 16\\nee\.st\.qacc_h\.l\.128\.ip %0, 16\\nee\.st\.qacc_h\.h\.32\.ip %0, 0" : "\+r"\(_p\) : : "memory"\);',
    'pie_st_qacc(_p);', src
  )
  src = re.sub(
    r'__asm__ volatile\("ee\.st\.qacc_l\.l\.128\.ip %0, 16\\nee\.st\.qacc_h\.l\.128\.ip %0, 16\\nee\.st\.qacc_l\.h\.32\.ip %0, 4\\nee\.st\.qacc_h\.h\.32\.ip %0, 0" : "\+[ar]"\(_o\) : +: "memory"\);',
    'pie_st_qacc_10((unsigned int*)_o);', src
  )
  src = re.sub(
    r'__asm__ volatile\("ee\.ld\.qacc_l\.l\.128\.ip %0, 16\\nee\.ld\.qacc_h\.l\.128\.ip %0, 16\\nee\.ld\.qacc_l\.h\.32\.ip %0, 4\\nee\.ld\.qacc_h\.h\.32\.ip %0, -36" :  : "a"\((.+?)\), "m"\(\*\(const unsigned int\(\*\)\[10\]\)\(?\1\)?\)\);',
    r'pie_ld_qacc((const unsigned int*)(\1));', src
  )

  # 2. Replace VLD_U / VLD_LU blocks (const or dynamic last byte offset)
  src = re.sub(
    r'__asm__ volatile\("addi %\[e\], %\[p\], (\d+)\\nee\.ld\.128\.usar\.ip q(\d+), %\[p\], 0\\nee\.vld\.128\.ip q\d+, %\[e\], 0\\nee\.src\.q q\2, q\2, q\d+" : \[e\]"=&r"\(_e\) : \[p\]"r"\(_p\), "m"\(\*\(const char\(\*\)\[16\]\)_p\)\);',
    lambda m: f'pie_vld_lu({m[2]}, _p);' if m[1] == "7" else f'pie_vld_u_n({m[2]}, _p, {int(m[1])+1});', src
  )
  src = re.sub(
    r'__asm__ volatile\("add %\[e\], %\[p\], %\[last\]\\nee\.ld\.128\.usar\.ip q(\d+), %\[p\], 0\\nee\.vld\.128\.ip q\d+, %\[e\], 0\\nee\.src\.q q\1, q\1, q\d+" : \[e\]"=&r"\(_e\) : \[p\]"r"\(_p\), "m"\(\*\(const char\(\*\)\[16\]\)_p\), \[last\]"r"\((.+?)\)\);',
    r'pie_vld_u_n(\1, _p, (\2) + 1);', src
  )
  src = re.sub(r'__asm__ volatile\("ee\.movi\.32\.q q(\d+), %0, 2\\nee\.movi\.32\.q q\1, %0, 3" :  : "r"\(0\)\);', r'pie_clear_h(\1);', src)

  # 3. Replace rur/wur.accx
  src = re.sub(r'__asm__ volatile\("rur\.accx_0 %0" : "=r"\(_v\)\);', '_v = pie_rur_accx_0();', src)
  src = re.sub(r'__asm__ volatile\("rur\.accx_1 %0" : "=r"\(_h\)\);', '_h = pie_rur_accx_1();', src)
  src = re.sub(r'__asm__ volatile\("rur\.accx_0 %0\\nrur\.accx_1 %1" : "=r"\(_l\), "=r"\(_h\)\);', '_l = (unsigned int)pie_rur_accx_0(); _h = pie_rur_accx_1();', src)
  src = re.sub(r'__asm__ volatile\("wur\.accx_0 %0\\nwur\.accx_1 %1" :  : "r"\(_l\), "r"\(_h\)\);', 'pie_wur_accx(_l, _h);', src)

  # 4. Replace ee.vmulas.<st>.accx.ld.ip qL, %0, 0, qa, qb
  def _repl_amac_ld(m):
    st, ql, qa, qb, ptr = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
    return f'{{ pie_vmulas_{st}_accx({qa}, {qb}); pie_vld({ql}, {ptr}); _pie.cycles -= 1; _pie.pie_insns -= 1; _pie.fused_insns += 1; }}'
  src = re.sub(
    r'__asm__ volatile\("ee\.vmulas\.(s8|u8|s16|u16)\.accx\.ld\.ip q(\d+), %0, 0, q(\d+), q(\d+)" :  : "r"\((.+?)\), "m"\(\*\(const char\(\*\)\[16\]\)\(\5\)\)\);',
    _repl_amac_ld, src
  )

  # 5b. Replace ee.vsmulas.<st>.qacc.ld.incp qL, %[p], qv, qs, sel
  def _repl_qsmac_ld(m):
    st, ql, qv, qs, sel = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
    return f'{{ pie_vsmulas_{st}_qacc({qv}, {qs}, {sel}); pie_vld({ql}, _p); _pie.cycles -= 1; _pie.pie_insns -= 1; _pie.fused_insns += 1; }}'
  src = re.sub(
    r'__asm__ volatile\("ee\.vsmulas\.(s8|s16)\.qacc\.ld\.incp q(\d+), %\[p\], q(\d+), q(\d+), (\d+)" : \[p\]"\+r"\(_p\) : "m"\(\*\(const char\(\*\)\[16\]\)_p\)\);',
    _repl_qsmac_ld, src
  )
  # 5c. Replace ee.vsmulas.<st>.qacc qv, qs, sel
  src = re.sub(
    r'__asm__ volatile\("ee\.vsmulas\.(s8|s16)\.qacc q(\d+), q(\d+), (\d+)" :  : \);',
    r'pie_vsmulas_\1_qacc(\2, \3, \4);', src
  )

  # 5. Replace ee.vmulas.<st>.qacc.ld.ip qL, %0, 0, qa, qb
  def _repl_qmac_ld(m):
    st, ql, qa, qb, ptr = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
    return f'{{ pie_vmulas_{st}_qacc({qa}, {qb}); pie_vld({ql}, {ptr}); _pie.cycles -= 1; _pie.pie_insns -= 1; _pie.fused_insns += 1; }}'
  src = re.sub(
    r'__asm__ volatile\("ee\.vmulas\.(s8|s16)\.qacc\.ld\.ip q(\d+), %0, 0, q(\d+), q(\d+)" :  : "r"\((.+?)\), "m"\(\*\(const char\(\*\)\[16\]\)\(\5\)\)\);',
    _repl_qmac_ld, src
  )

  # 6. Replace fused ALU + ld.incp: ee.<op>.<st>.ld.incp qL, %[p], qd, qa, qb
  def _repl_alu_ld(m):
    ssai, op, st, ql, qd, qa, qb = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5), m.group(6), m.group(7)
    pre = f"pie_ssai({ssai}); " if ssai else ""
    return f'{{ {pre}pie_{op}_{st}({qd}, {qa}, {qb}); pie_vld({ql}, _p); _pie.cycles -= 1; _pie.pie_insns -= 1; _pie.fused_insns += 1; }}'
  src = re.sub(
    r'__asm__ volatile\("(?:ssai (\d+)\\n)?ee\.(vadds|vsubs|vmul|vmin|vmax)\.(s8|u8|s16|u16|s32)\.ld\.incp q(\d+), %\[p\], q(\d+), q(\d+), q(\d+)" : \[p\]"\+r"\(_p\) : "m"\(\*\(const char\(\*\)\[16\]\)_p\)\);',
    _repl_alu_ld, src
  )

  # the low half, the rest of the register stays
  src = re.sub(r'__asm__ volatile\("ee\.vld\.l\.64\.ip q(\d+), %0, 0" :  : "r"\((.+?)\), "m"\(\*\(const char\(\*\)\[8\]\)\(\2\)\)\);', r'pie_vld_l(\1, \2);', src)

  # 7. Replace ee.vld.128.ip qd, %0, 0 (handles both (ptr) and _p forms)
  src = re.sub(
    r'__asm__ volatile\("ee\.vld\.128\.ip q(\d+), %0, 0" :  : "r"\((.+?)\), "m"\(\*\(const char\(\*\)\[16\]\)\(?\2\)?\)\);',
    r'pie_vld(\1, \2);', src
  )

  # 8. Replace ee.vldbc.{8,16,32}.ip qd, %0, 0
  src = re.sub(
    r'__asm__ volatile\("ee\.vldbc\.(8|16|32)\.ip q(\d+), %0, 0" :  : "r"\((.+?)\), "m"\(.+?\)\);',
    r'pie_vldbc_\1(\2, \3);', src
  )

  # 9. Replace ee.vst.128.ip qv, %0, 0
  src = re.sub(
    r'__asm__ volatile\("ee\.vst\.128\.ip q(\d+), %0, 0" :  : "r"\((.+?)\) : "memory"\);',
    r'pie_vst(\1, \2);', src
  )

  src = re.sub(r'__asm__ volatile\("ee\.vst\.(l|h)\.64\.ip q(\d+), %0, 0" :  : "r"\((.+?)\) : "memory"\);', r'pie_vst_\1(\2, \3);', src)

  # one that changes both of its operands, with the copies before and after it
  def _repl_zip(m):
    return "{ " + " ".join(re.sub(r"ee\.(\w+?)(?:\.(8|16))? (.*)", lambda x: f"pie_{x[1]}{'_'+x[2] if x[2] else ''}({x[3].replace('q', '')});", line)
                           for line in m[1].split("\\n")) + " }"
  src = re.sub(r'__asm__ volatile\("((?:ee\.orq [^"\\]*\\n)*ee\.vu?n?zip\.(?:8|16) [^"\\]*(?:\\nee\.orq [^"\\]*)?)" :  : \);', _repl_zip, src)
  src = re.sub(
    r'__asm__ volatile\("loopgtz %3, 1f\\nl8ui %2, %0, 0\\naddi %0, %0, 1\\ns8i %2, %1, 0\\naddi %1, %1, 1\\n1:"'
    r' : "\+r"\(s\), "\+r"\(d\), "=&r"\(_v\) : "r"\(n\) : "memory"\);',
    '{ unsigned char *_d = (unsigned char*)d; const unsigned char *_s = (const unsigned char*)s; for (int _i = 0; _i < n; _i++) _d[_i] = _s[_i]; (void)_v; }',
    src
  )
  src = re.sub(r'__asm__ volatile\("(ee\.ldxq\.32 [^"]*)" :  : "r"\((.*?)\)(?: : "memory")?\);(?= *$)', lambda m: "{ const void *_p = (const void*)(%s); %s }" % (m[2], " ".join(
    re.sub(r"ee\.ldxq\.32 q(\d), q(\d), %0, (\d), (\d)", r"pie_ldxq_32(\1, \2, _p, \3, \4);", x) for x in m[1].split("\\n"))), src, flags=re.M)
  src = re.sub(r'__asm__ volatile\("ee\.srcmb\.(s8|s16)\.qacc q(\d+), %0, 0" :  : "r"\((\d+)\)\);', r'pie_srcmb_\1(\2, \3);', src)

  # 10. Replace simple register-only PIE ops (including standalone ssai & SAR-decoupled vmul/vsl/vsr)
  src = re.sub(r'__asm__ volatile\("ssai (\d+)" :  : \);', r'pie_ssai(\1);', src)
  src = re.sub(r'__asm__ volatile\("ee\.zero\.q q(\d+)" :  : \);', r'pie_vzero(\1);', src)
  src = re.sub(r'__asm__ volatile\("ee\.zero\.accx" :  : \);', r'pie_zero_accx();', src)
  src = re.sub(r'__asm__ volatile\("ee\.zero\.qacc" :  : \);', r'pie_zero_qacc();', src)
  src = re.sub(r'__asm__ volatile\("ee\.(andq|orq|xorq) q(\d+), q(\d+), q(\d+)" :  : \);', r'pie_\1(\2, \3, \4);', src)
  src = re.sub(r'__asm__ volatile\("ee\.(vadds|vsubs|vmin|vmax)\.(s8|s16|s32) q(\d+), q(\d+), q(\d+)" :  : \);', r'pie_\1_\2(\3, \4, \5);', src)
  src = re.sub(r'__asm__ volatile\("ee\.vcmp\.(lt|eq)\.(s8|s16|s32) q(\d+), q(\d+), q(\d+)" :  : \);', r'pie_vcmp_\1_\2(\3, \4, \5);', src)
  src = re.sub(r'__asm__ volatile\("(?:ssai (\d+)\\n)?ee\.vmul\.(s8|u8|s16|u16) q(\d+), q(\d+), q(\d+)" :  : \);',
               lambda m: f'{{ {"pie_ssai("+m[1]+"); " if m[1] else ""}pie_vmul_{m[2]}({m[3]}, {m[4]}, {m[5]}); }}', src)
  src = re.sub(r'__asm__ volatile\("(?:ssai (\d+)\\n)?ee\.(vsl|vsr)\.32 q(\d+), q(\d+)" :  : \);',
               lambda m: f'{{ {"pie_ssai("+m[1]+"); " if m[1] else ""}pie_{m[2]}_32({m[3]}, {m[4]}); }}', src)
  src = re.sub(r'__asm__ volatile\("ee\.vmulas\.(s8|u8|s16|u16)\.accx q(\d+), q(\d+)" :  : \);', r'pie_vmulas_\1_accx(\2, \3);', src)
  src = re.sub(r'__asm__ volatile\("ee\.vmulas\.(s8|s16)\.qacc q(\d+), q(\d+)" :  : \);', r'pie_vmulas_\1_qacc(\2, \3);', src)

  assert "__asm__" not in src, f"Untranslated __asm__ remained:\n{[l for l in src.splitlines() if '__asm__' in l]}"
  return PIE_RUNTIME_H + "\n" + src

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
