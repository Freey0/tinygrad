/* Commands (0x50+) for the tinygrad ESP32-S3 RPC firmware that run the model_forward() of an exported model. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "esp_psram.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"
#include "model_tensors.h"  // N_INPUTS, N_STATES, N_OUTPUTS, TENSOR_BYTES and FORWARD(t), written by bench.py

enum { CMD_LOAD = 0x50, CMD_RUN, CMD_SET, CMD_GET, CMD_WEIGHTS };

// the weights, if they are not in the image
extern uint8_t _ext_ram_noinit_start[], _ext_ram_noinit_end[];

// the inputs, the states that a streaming model gets from its last run, the outputs, the states for its next run
enum { N_TENSORS = N_INPUTS + N_STATES + N_OUTPUTS + N_STATES };
static const uint32_t g_size[N_TENSORS] = TENSOR_BYTES;
static void *g_tensor[N_TENSORS];

static int fail(uint8_t *resp, uint32_t cap, uint32_t *rlen, const char *msg) {
  int n = snprintf((char *)resp, cap, "%s", msg);
  *rlen = n < 0 ? 0 : (uint32_t)n;
  return 1;
}

int tinygrad_rpc_ext(uint8_t cmd, const uint8_t *p, uint32_t len, uint8_t *resp, uint32_t cap, uint32_t *rlen) {
  if (cmd < CMD_LOAD || cmd > CMD_WEIGHTS) return -1;
  uint32_t u[3] = {0};
  memcpy(u, p, len < sizeof(u) ? len : sizeof(u));
  const uint32_t weights = _ext_ram_noinit_end - _ext_ram_noinit_start;
  if (cmd == CMD_WEIGHTS) {  // offset, data
    if (len < 4 || u[0] > weights || len - 4 > weights - u[0]) return fail(resp, cap, rlen, "more weights than the model has");
    memcpy(_ext_ram_noinit_start + u[0], p + 4, len - 4);
    return 0;
  }
  if (cmd == CMD_LOAD) {  // bytes and crc of the weights -> PSRAM in use
    if (u[0] != weights || u[1] != esp_rom_crc32_le(0, _ext_ram_noinit_start, weights)) return fail(resp, cap, rlen, "these are not the weights of the model");
    for (int i = 0; i < N_TENSORS; i++)
      if (!g_tensor[i] && !(g_tensor[i] = heap_caps_aligned_alloc(16, (g_size[i] + 31u) & ~15u, MALLOC_CAP_SPIRAM)))
        return fail(resp, cap, rlen, "the model does not fit");
    for (int i = N_INPUTS; i < N_INPUTS + N_STATES; i++) memset(g_tensor[i], 0, g_size[i]);
    uint32_t used = esp_psram_get_size() - heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    memcpy(resp, &used, 4);
    *rlen = 4;
    return 0;
  }
  if (!g_tensor[N_TENSORS - 1]) return fail(resp, cap, rlen, "no model");
  if (cmd == CMD_RUN) {  // -> microseconds
    // the inputs are sent once, but each run finds them in the cache like new ones, as far as they fit. ESP-DL gets them before each run
    for (int i = 0; i < N_INPUTS; i++) for (uint32_t o = 0; o < g_size[i]; o += 64) (void)*((volatile uint8_t *)g_tensor[i] + o);
    int64_t t0 = esp_timer_get_time();
    FORWARD(g_tensor);
    for (int i = N_INPUTS; i < N_INPUTS + N_STATES; i++) {
      void *last = g_tensor[i];
      g_tensor[i] = g_tensor[i + N_STATES + N_OUTPUTS];
      g_tensor[i + N_STATES + N_OUTPUTS] = last;
    }
    uint32_t us = (uint32_t)(esp_timer_get_time() - t0);
    memcpy(resp, &us, 4);
    *rlen = 4;
    return 0;
  }
  // CMD_SET: input, offset, data. CMD_GET: output, offset, size
  uint32_t i = u[0] + (cmd == CMD_GET ? N_INPUTS + N_STATES : 0), n = cmd == CMD_SET ? len - 8 : u[2];
  if (u[0] >= (cmd == CMD_GET ? N_OUTPUTS : N_INPUTS) || n > cap || u[1] > g_size[i] || n > g_size[i] - u[1]) return fail(resp, cap, rlen, "no such tensor");
  if (cmd == CMD_SET) memcpy((uint8_t *)g_tensor[i] + u[1], p + 8, n);
  else memcpy(resp, (uint8_t *)g_tensor[i] + u[1], *rlen = n);
  return 0;
}
