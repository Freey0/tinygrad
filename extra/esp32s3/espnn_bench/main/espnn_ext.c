/* esp-nn benchmark extension commands (0x40+) for the tinygrad ESP32-S3 RPC firmware. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "sdkconfig.h"
#include "esp_heap_caps.h"
#include "esp_memory_utils.h"
#include "esp_timer.h"
#include "esp_nn.h"
#include "esp_nn_multicore.h"

#ifndef CONFIG_NN_OPTIMIZED
#define CONFIG_NN_OPTIMIZED 0
#endif
#ifndef CONFIG_NN_SKIP_NUDGE
#define CONFIG_NN_SKIP_NUDGE 0
#endif

void *tinygrad_rpc_buf(uint32_t id, uint32_t *size);

typedef struct __attribute__((packed)) {
  uint32_t in_id, flt_id, bias_id, mult_id, shift_id, out_id;
  int32_t ih, iw, ic, oh, ow, oc, kh, kw, sh, sw, ph, pw, in_off, out_off, amin, amax;
  uint32_t iters, flags;
} nn_conv_req_t;

typedef struct __attribute__((packed)) { uint32_t scratch_size, scratch_internal, dual_core, iters; } nn_conv_resp_t;

static void *g_scratch = NULL;
static uint32_t g_scratch_size = 0;

void tinygrad_rpc_ext_reset(void) {
  heap_caps_free(g_scratch);
  g_scratch = NULL;
  g_scratch_size = 0;
}

static int fail(uint8_t *resp, uint32_t cap, uint32_t *rlen, int code, const char *msg) {
  int n = snprintf((char *)resp, cap, "%s", msg);
  *rlen = n < 0 ? 0 : ((uint32_t)n < cap ? (uint32_t)n : cap - 1);
  return code;
}

static void *buf(uint32_t id, uint32_t need) {
  uint32_t sz = 0;
  void *p = tinygrad_rpc_buf(id, &sz);
  return (p && sz >= need) ? p : NULL;
}

int tinygrad_rpc_ext(uint8_t cmd, const uint8_t *p, uint32_t len, uint8_t *resp, uint32_t cap, uint32_t *rlen) {
  if (cmd == 0x40) {
    int n = snprintf((char *)resp, cap, "esp-nn optimized=%d skip_nudge=%d dual_core_supported=%d dcache=%dKB cpu=%dMHz",
                     CONFIG_NN_OPTIMIZED, CONFIG_NN_SKIP_NUDGE, ESP_NN_DUAL_CORE_SUPPORTED,
                     CONFIG_ESP32S3_DATA_CACHE_SIZE / 1024, CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
    *rlen = n < 0 ? 0 : (uint32_t)n;
    return 0;
  }
  if (cmd != 0x41) return -1;

  nn_conv_req_t r;
  if (len != sizeof(r)) return fail(resp, cap, rlen, 1, "bad conv request size");
  memcpy(&r, p, sizeof(r));
  if (!r.iters || r.iters > 64 || sizeof(nn_conv_resp_t) + 4 * r.iters > cap) return fail(resp, cap, rlen, 1, "bad iters");

  const int8_t *in = buf(r.in_id, (uint32_t)(r.ih * r.iw * r.ic));
  const int8_t *flt = buf(r.flt_id, (uint32_t)(r.oc * r.kh * r.kw * r.ic));
  const int32_t *bias = buf(r.bias_id, 4u * (uint32_t)r.oc);
  int32_t *mult = buf(r.mult_id, 4u * (uint32_t)r.oc);
  int32_t *shift = buf(r.shift_id, 4u * (uint32_t)r.oc);
  int8_t *out = buf(r.out_id, (uint32_t)(r.oh * r.ow * r.oc));
  if (!in || !flt || !bias || !mult || !shift || !out) return fail(resp, cap, rlen, 2, "missing or short buffer");

  data_dims_t in_d = { .width = r.iw, .height = r.ih, .channels = r.ic, .extra = 1 };
  data_dims_t flt_d = { .width = r.kw, .height = r.kh, .channels = r.ic, .extra = 1 };
  data_dims_t out_d = { .width = r.ow, .height = r.oh, .channels = r.oc, .extra = 1 };
  conv_params_t prm = { .in_offset = r.in_off, .out_offset = r.out_off, .stride = { r.sw, r.sh },
                        .padding = { r.pw, r.ph }, .dilation = { 1, 1 }, .activation = { r.amin, r.amax } };
  quant_data_t qnt = { .shift = shift, .mult = mult };

  int need = esp_nn_get_conv_scratch_size(&in_d, &flt_d, &out_d, &prm);
  uint32_t want = (need > 0 ? (uint32_t)need : 0) + 16;
  if (want > g_scratch_size) {
    heap_caps_free(g_scratch);
    g_scratch = heap_caps_aligned_alloc(16, want, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!g_scratch) g_scratch = heap_caps_aligned_alloc(16, want, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    g_scratch_size = g_scratch ? want : 0;
    if (!g_scratch) return fail(resp, cap, rlen, 3, "scratch oom");
  }
  esp_nn_set_conv_scratch_buf(g_scratch);

  uint32_t dual = 0;
#if ESP_NN_DUAL_CORE_SUPPORTED
  if (!!(r.flags & 1) != !!esp_nn_dual_core_active()) {
    if (r.flags & 1) esp_nn_dual_core_enable(); else esp_nn_dual_core_disable();
  }
  dual = esp_nn_dual_core_active() ? 1 : 0;
#endif

  nn_conv_resp_t hdr = { need > 0 ? (uint32_t)need : 0, (uint32_t)esp_ptr_internal(g_scratch), dual, r.iters };
  uint32_t *times = (uint32_t *)(resp + sizeof(hdr));
  for (uint32_t i = 0; i < r.iters; i++) {
    int64_t t0 = esp_timer_get_time();
    esp_nn_conv_s8(&in_d, in, &flt_d, flt, bias, &out_d, out, &prm, &qnt);
    int64_t dt = esp_timer_get_time() - t0;
    times[i] = (uint32_t)(dt > 0 ? dt : 0);
  }
  memcpy(resp, &hdr, sizeof(hdr));
  *rlen = sizeof(hdr) + 4 * r.iters;
  return 0;
}
