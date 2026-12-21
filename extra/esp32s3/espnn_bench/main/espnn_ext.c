/* esp-nn benchmark commands for the tinygrad ESP32-S3 RPC firmware.
 * Runs esp-nn kernels on buffers allocated over RPC (the same buffers tinygrad kernels read and write),
 * timed with the same esp_timer clock as CMD_EXEC. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "sdkconfig.h"
#include "esp_heap_caps.h"
#include "esp_memory_utils.h"
#include "esp_timer.h"
#include "esp_nn.h"
#include "esp_nn_multicore.h"

void *tinygrad_rpc_buf(uint32_t id, uint32_t *size);

enum { CMD_NN_INFO = 0x40, CMD_NN_CONV = 0x41 };
enum { NN_FLAG_DUAL_CORE = 1 };
#define NN_MAX_ITERS 64

typedef struct __attribute__((packed)) {
  uint32_t in_id, filter_id, bias_id, mult_id, shift_id, out_id;
  int32_t in_h, in_w, in_c, out_h, out_w, out_c, k_h, k_w, stride_h, stride_w, pad_h, pad_w;
  int32_t in_offset, out_offset, act_min, act_max;
  uint32_t iters, flags;
} nn_conv_req_t;

typedef struct __attribute__((packed)) {
  uint32_t scratch_size, scratch_internal, dual_core, iters;
} nn_conv_resp_t;

static void *g_scratch = NULL;
static uint32_t g_scratch_size = 0;

static int fail(uint8_t *resp, uint32_t cap, uint32_t *resp_len, int code, const char *msg) {
  int n = snprintf((char *)resp, cap, "%s", msg);
  *resp_len = n < 0 ? 0 : ((uint32_t)n < cap ? (uint32_t)n : cap - 1);
  return code;
}

static void *buf(uint32_t id, uint32_t need) {
  uint32_t size = 0;
  void *p = tinygrad_rpc_buf(id, &size);
  return (p && size >= need) ? p : NULL;
}

static int nn_conv(const uint8_t *p, uint32_t len, uint8_t *resp, uint32_t cap, uint32_t *resp_len) {
  nn_conv_req_t r;
  if (len != sizeof(r)) return fail(resp, cap, resp_len, 1, "bad conv request size");
  memcpy(&r, p, sizeof(r));
  if (r.iters == 0 || r.iters > NN_MAX_ITERS || sizeof(nn_conv_resp_t) + 4 * r.iters > cap) return fail(resp, cap, resp_len, 1, "bad iters");
  const int8_t *in = buf(r.in_id, (uint32_t)(r.in_h * r.in_w * r.in_c));
  const int8_t *filter = buf(r.filter_id, (uint32_t)(r.out_c * r.k_h * r.k_w * r.in_c));
  const int32_t *bias = buf(r.bias_id, 4u * (uint32_t)r.out_c);
  int32_t *mult = buf(r.mult_id, 4u * (uint32_t)r.out_c), *shift = buf(r.shift_id, 4u * (uint32_t)r.out_c);
  int8_t *out = buf(r.out_id, (uint32_t)(r.out_h * r.out_w * r.out_c));
  if (!in || !filter || !bias || !mult || !shift || !out) return fail(resp, cap, resp_len, 2, "missing or short buffer");

  data_dims_t in_dims = { .width = r.in_w, .height = r.in_h, .channels = r.in_c, .extra = 1 };
  data_dims_t filter_dims = { .width = r.k_w, .height = r.k_h, .channels = r.in_c, .extra = 1 };
  data_dims_t out_dims = { .width = r.out_w, .height = r.out_h, .channels = r.out_c, .extra = 1 };
  conv_params_t params = { .in_offset = r.in_offset, .out_offset = r.out_offset, .stride = { r.stride_w, r.stride_h },
                           .padding = { r.pad_w, r.pad_h }, .dilation = { 1, 1 }, .activation = { r.act_min, r.act_max } };
  quant_data_t quant = { .shift = shift, .mult = mult };

  /* Scratch is set up once per layer, as TFLite Micro does in Prepare; it is not part of the timed call. */
  int need = esp_nn_get_conv_scratch_size(&in_dims, &filter_dims, &out_dims, &params);
  if (need < 0) need = 0;
  if ((uint32_t)need + 16 > g_scratch_size) {
    heap_caps_free(g_scratch);
    g_scratch_size = (uint32_t)need + 16;
    g_scratch = heap_caps_aligned_alloc(16, g_scratch_size, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!g_scratch) g_scratch = heap_caps_aligned_alloc(16, g_scratch_size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!g_scratch) { g_scratch_size = 0; return fail(resp, cap, resp_len, 3, "scratch oom"); }
  }
  esp_nn_set_conv_scratch_buf(g_scratch);

#if ESP_NN_DUAL_CORE_SUPPORTED
  if (r.flags & NN_FLAG_DUAL_CORE) { if (!esp_nn_dual_core_active()) esp_nn_dual_core_enable(); }
  else if (esp_nn_dual_core_active()) esp_nn_dual_core_disable();
  uint32_t dual = esp_nn_dual_core_active() ? 1 : 0;
#else
  uint32_t dual = 0;
#endif

  nn_conv_resp_t hdr = { (uint32_t)need, (uint32_t)esp_ptr_internal(g_scratch), dual, r.iters };
  uint32_t *times = (uint32_t *)(resp + sizeof(hdr));
  for (uint32_t i = 0; i < r.iters; i++) {
    int64_t t0 = esp_timer_get_time();
    esp_nn_conv_s8(&in_dims, in, &filter_dims, filter, bias, &out_dims, out, &params, &quant);
    int64_t dt = esp_timer_get_time() - t0;
    times[i] = (uint32_t)(dt > 0 ? dt : 0);
  }
  memcpy(resp, &hdr, sizeof(hdr));
  *resp_len = sizeof(hdr) + 4 * r.iters;
  return 0;
}

int tinygrad_rpc_ext(uint8_t cmd, const uint8_t *p, uint32_t len, uint8_t *resp, uint32_t cap, uint32_t *resp_len) {
  switch (cmd) {
    case CMD_NN_INFO: {
#if defined(CONFIG_NN_OPTIMIZED)
      const int opt = 1;
#else
      const int opt = 0;
#endif
#if defined(CONFIG_NN_SKIP_NUDGE)
      const int skip_nudge = 1;
#else
      const int skip_nudge = 0;
#endif
#ifdef CONFIG_ESP32S3_DATA_CACHE_SIZE
      const int dcache_kb = CONFIG_ESP32S3_DATA_CACHE_SIZE / 1024;
#else
      const int dcache_kb = 0;
#endif
      int n = snprintf((char *)resp, cap, "esp-nn optimized=%d skip_nudge=%d dual_core_supported=%d dcache=%dKB cpu=%dMHz",
                       opt, skip_nudge, ESP_NN_DUAL_CORE_SUPPORTED, dcache_kb, CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
      *resp_len = n < 0 ? 0 : (uint32_t)n;
      return 0;
    }
    case CMD_NN_CONV: return nn_conv(p, len, resp, cap, resp_len);
    default: return -1;
  }
}
