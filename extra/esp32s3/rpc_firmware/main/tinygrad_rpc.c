/* tinygrad ESP32-S3 Binary RPC Server (ESP-IDF 5.x)
 * Frame: 'T','G' | cmd(u8) | flags(u8) | seq(u16 LE) | len(u32 LE) | payload | crc32(u32 LE) */
#include <stdint.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "esp_attr.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_rom_crc.h"
#if defined(__has_include) && __has_include("esp_cache.h")
#include "esp_cache.h"
#define TINYGRAD_HAS_ESP_CACHE 1
#endif
#ifndef TINYGRAD_USE_UART0
#include "driver/usb_serial_jtag.h"
#else
#include "driver/uart.h"
#endif

#define RPC_MAX_PAYLOAD 4200
#define MAX_BUFS 256
#define MAX_ARGS 64
#define IRAM_POOL_SIZE (64 * 1024)
enum { CMD_PING = 1, CMD_ALLOC, CMD_FREE, CMD_WRITE, CMD_READ, CMD_EXEC, CMD_RESET };
enum { CAP_DATA = 0, CAP_EXEC = 1, CAP_PSRAM = 2 };

typedef struct __attribute__((packed)) { uint8_t m[2], cmd, flags; uint16_t seq; uint32_t len; } rpc_hdr_t;
typedef struct { uint8_t used, caps; uint32_t size; void *ptr; } rpc_buf_t;

static rpc_buf_t g_bufs[MAX_BUFS];
static uint32_t IRAM_ATTR g_iram_pool[IRAM_POOL_SIZE / 4];
static uint32_t g_iram_used = 0;
static uint8_t g_rx[sizeof(rpc_hdr_t) + RPC_MAX_PAYLOAD], g_tx[sizeof(rpc_hdr_t) + RPC_MAX_PAYLOAD + 4];

static void io_init(void) {
#ifndef TINYGRAD_USE_UART0
  usb_serial_jtag_driver_config_t cfg = { .tx_buffer_size = 8192, .rx_buffer_size = 8192 };
  usb_serial_jtag_driver_install(&cfg);
#else
  uart_config_t cfg = { .baud_rate = 921600, .data_bits = UART_DATA_8_BITS, .stop_bits = UART_STOP_BITS_1, .source_clk = UART_SCLK_DEFAULT };
  uart_driver_install(UART_NUM_0, 8192, 8192, 0, NULL, 0);
  uart_param_config(UART_NUM_0, &cfg);
#endif
}

static void io_read(uint8_t *dst, size_t n) {
  for (size_t got = 0; got < n;) {
#ifndef TINYGRAD_USE_UART0
    int r = usb_serial_jtag_read_bytes(dst + got, n - got, pdMS_TO_TICKS(100));
#else
    int r = uart_read_bytes(UART_NUM_0, dst + got, n - got, pdMS_TO_TICKS(100));
#endif
    if (r > 0) got += (size_t)r;
  }
}

static void io_write(const uint8_t *src, size_t n) {
  for (size_t sent = 0; sent < n;) {
#ifndef TINYGRAD_USE_UART0
    int w = usb_serial_jtag_write_bytes((const char *)(src + sent), n - sent, pdMS_TO_TICKS(100));
#else
    int w = uart_write_bytes(UART_NUM_0, (const char *)(src + sent), n - sent);
#endif
    if (w > 0) sent += (size_t)w;
  }
}

static void send_frame(uint8_t cmd, uint8_t flags, uint16_t seq, const void *payload, uint32_t len) {
  rpc_hdr_t h = { {'T', 'G'}, cmd, flags, seq, len };
  memcpy(g_tx, &h, sizeof(h));
  if (len) memcpy(g_tx + sizeof(h), payload, len);
  uint32_t crc = esp_rom_crc32_le(0, g_tx, sizeof(h) + len);
  memcpy(g_tx + sizeof(h) + len, &crc, 4);
  io_write(g_tx, sizeof(h) + len + 4);
}

static void send_err(uint8_t cmd, uint16_t seq, uint8_t code, const char *msg) { send_frame(cmd, code, seq, msg, strlen(msg)); }

static void iram_write(void *base, uint32_t off, const uint8_t *src, uint32_t len) {
  /* Xtensa IRAM requires 32-bit aligned accesses. */
  for (uint32_t i = 0; i < len; i++) {
    uintptr_t a = (uintptr_t)base + off + i;
    volatile uint32_t *wp = (volatile uint32_t *)(a & ~(uintptr_t)3);
    uint32_t sh = (a & 3u) * 8u;
    *wp = (*wp & ~(0xFFu << sh)) | ((uint32_t)src[i] << sh);
  }
}

static void iram_read(const void *base, uint32_t off, uint8_t *dst, uint32_t len) {
  for (uint32_t i = 0; i < len; i++) {
    uintptr_t a = (uintptr_t)base + off + i;
    dst[i] = (uint8_t)((*(const volatile uint32_t *)(a & ~(uintptr_t)3) >> ((a & 3u) * 8u)) & 0xFFu);
  }
}

static rpc_buf_t *get_buf(uint32_t id) { return (id >= 1 && id <= MAX_BUFS && g_bufs[id - 1].used) ? &g_bufs[id - 1] : NULL; }

/* Extension API: firmware that links an extra source (e.g. extra/esp32s3/espnn_bench) can serve commands >= 0x40. */
void *tinygrad_rpc_buf(uint32_t id, uint32_t *size) {
  rpc_buf_t *b = get_buf(id);
  if (!b || b->caps == CAP_EXEC) return NULL;
  if (size) *size = b->size;
  return b->ptr;
}
/* Returns <0 for an unknown command, 0 with *resp_len bytes in resp on success, or an error code > 0. */
__attribute__((weak)) int tinygrad_rpc_ext(uint8_t cmd, const uint8_t *p, uint32_t len, uint8_t *resp, uint32_t cap, uint32_t *resp_len) {
  (void)cmd; (void)p; (void)len; (void)resp; (void)cap; (void)resp_len;
  return -1;
}

static void reset_bufs(void) {
  for (int i = 0; i < MAX_BUFS; i++) if (g_bufs[i].used) {
    if (g_bufs[i].caps != CAP_EXEC) heap_caps_free(g_bufs[i].ptr);
    g_bufs[i].used = 0;
  }
  g_iram_used = 0;
}

static void *iram_pool_alloc(uint32_t sz) {
  /* Reuse freed IRAM gaps or bump-allocate from the 64 KB IRAM_ATTR executable pool. */
  uintptr_t base = (uintptr_t)g_iram_pool;
  uint32_t cand = 0;
  while (cand + sz <= IRAM_POOL_SIZE) {
    uint32_t next = cand;
    for (int i = 0; i < MAX_BUFS; i++) {
      if (!g_bufs[i].used || g_bufs[i].caps != CAP_EXEC) continue;
      uint32_t lo = (uint32_t)((uintptr_t)g_bufs[i].ptr - base), hi = lo + g_bufs[i].size;
      if (cand < hi && lo < cand + sz && hi > next) next = (hi + 15u) & ~15u;
    }
    if (next == cand) { if (cand + sz > g_iram_used) g_iram_used = cand + sz; return (void *)(base + cand); }
    cand = next;
  }
  return NULL;
}

static void handle_cmd(uint8_t cmd, uint16_t seq, const uint8_t *p, uint32_t len) {
  static uint8_t resp[RPC_MAX_PAYLOAD];
  uint32_t u[4] = {0};
  if (len >= 4) memcpy(u, p, len < 16 ? len : 16);
  switch (cmd) {
    case CMD_PING: {
      uint32_t info[6] = { 1, (uint32_t)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
        (uint32_t)heap_caps_get_free_size(MALLOC_CAP_SPIRAM), IRAM_POOL_SIZE - g_iram_used, 1, 240 };
      send_frame(cmd, 0, seq, info, sizeof(info));
      return;
    }
    case CMD_RESET: reset_bufs(); send_frame(cmd, 0, seq, NULL, 0); return;
    case CMD_ALLOC: {
      if (len < 8) { send_err(cmd, seq, 1, "bad alloc"); return; }
      int slot = -1;
      for (int i = 0; i < MAX_BUFS && slot < 0; i++) if (!g_bufs[i].used) slot = i;
      if (slot < 0) { send_err(cmd, seq, 2, "full"); return; }
      uint32_t sz = (u[0] + 15u) & ~15u;
      if (!sz) sz = 16;
      void *ptr = (u[1] == CAP_EXEC) ? iram_pool_alloc(sz)
                : (u[1] == CAP_PSRAM) ? heap_caps_aligned_alloc(16, sz, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)
                : heap_caps_aligned_alloc(16, sz, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
      if (!ptr && u[1] == CAP_DATA) ptr = heap_caps_aligned_alloc(16, sz, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
      if (!ptr) { send_err(cmd, seq, 3, "oom"); return; }
      g_bufs[slot] = (rpc_buf_t){ 1, (uint8_t)u[1], sz, ptr };
      uint32_t out[2] = { (uint32_t)(slot + 1), (uint32_t)(uintptr_t)ptr };
      send_frame(cmd, 0, seq, out, sizeof(out));
      return;
    }
    case CMD_FREE: {
      rpc_buf_t *b = (len >= 4) ? get_buf(u[0]) : NULL;
      if (b) { if (b->caps != CAP_EXEC) heap_caps_free(b->ptr); b->used = 0; }
      send_frame(cmd, 0, seq, NULL, 0);
      return;
    }
    case CMD_WRITE: {
      rpc_buf_t *b = (len >= 8) ? get_buf(u[0]) : NULL;
      if (!b || u[1] + (len - 8) > b->size) { send_err(cmd, seq, 4, "write oob"); return; }
      if (b->caps == CAP_EXEC) iram_write(b->ptr, u[1], p + 8, len - 8);
      else memcpy((uint8_t *)b->ptr + u[1], p + 8, len - 8);
      send_frame(cmd, 0, seq, NULL, 0);
      return;
    }
    case CMD_READ: {
      rpc_buf_t *b = (len >= 12) ? get_buf(u[0]) : NULL;
      if (!b || u[1] + u[2] > b->size || u[2] > RPC_MAX_PAYLOAD) { send_err(cmd, seq, 4, "read oob"); return; }
      if (b->caps == CAP_EXEC) iram_read(b->ptr, u[1], resp, u[2]);
      else memcpy(resp, (const uint8_t *)b->ptr + u[1], u[2]);
      send_frame(cmd, 0, seq, resp, u[2]);
      return;
    }
    case CMD_EXEC: {
      rpc_buf_t *c = (len >= 16) ? get_buf(u[0]) : NULL;
      if (!c || c->caps != CAP_EXEC || u[1] >= c->size || u[2] > MAX_ARGS || len < 16 + u[2] * 4) { send_err(cmd, seq, 5, "bad exec"); return; }
      uint32_t kargs[MAX_ARGS];
      if (u[2]) memcpy(kargs, p + 16, u[2] * 4);
      __asm__ volatile("isync; dsync" ::: "memory");
#ifdef TINYGRAD_HAS_ESP_CACHE
      (void)esp_cache_msync(c->ptr, c->size, ESP_CACHE_MSYNC_FLAG_DIR_C2M | ESP_CACHE_MSYNC_FLAG_UNALIGNED);
#endif
      int64_t t0 = esp_timer_get_time();
      ((void (*)(const uint32_t *))((uintptr_t)c->ptr + u[1]))(kargs);
      int64_t dt = esp_timer_get_time() - t0;
      struct __attribute__((packed)) { int32_t st; uint64_t us; } out = { 0, (uint64_t)(dt > 0 ? dt : 0) };
      send_frame(cmd, 0, seq, &out, sizeof(out));
      return;
    }
    default: {
      uint32_t rlen = 0;
      int st = tinygrad_rpc_ext(cmd, p, len, resp, sizeof(resp), &rlen);
      if (st < 0) send_err(cmd, seq, 0xFF, "unknown cmd");
      else send_frame(cmd, (uint8_t)st, seq, resp, rlen); /* on error, resp holds the message */
    }
  }
}

void app_main(void) {
  io_init();
  for (;;) {
    uint8_t b = 0;
    io_read(&b, 1);
    while (1) { if (b == 'T') { io_read(&b, 1); if (b == 'G') break; } else io_read(&b, 1); }
    g_rx[0] = 'T'; g_rx[1] = 'G';
    io_read(g_rx + 2, sizeof(rpc_hdr_t) - 2);
    rpc_hdr_t h;
    memcpy(&h, g_rx, sizeof(h));
    if (h.len > RPC_MAX_PAYLOAD) { send_err(h.cmd, h.seq, 6, "too large"); continue; }
    if (h.len) io_read(g_rx + sizeof(h), h.len);
    uint32_t exp_crc = 0;
    io_read((uint8_t *)&exp_crc, 4);
    if (exp_crc != esp_rom_crc32_le(0, g_rx, sizeof(h) + h.len)) { send_err(h.cmd, h.seq, 7, "crc"); continue; }
    handle_cmd(h.cmd, h.seq, g_rx + sizeof(h), h.len);
  }
}
