/* tinygrad ESP32-S3 Binary RPC Server (ESP-IDF 5.x)
 * Frame: 'T','G' | cmd(u8) | flags(u8) | seq(u16 LE) | len(u32 LE) | payload | crc32(u32 LE) */
#include <stdint.h>
#include <string.h>
#include "sdkconfig.h"
#include "freertos/FreeRTOS.h"
#if !defined(TINYGRAD_NO_SMP) && !defined(CONFIG_FREERTOS_UNICORE)
#include "freertos/task.h"
#define TINYGRAD_HAS_SMP 1
#endif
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
#define IO_RD(p, n) usb_serial_jtag_read_bytes((p), (n), pdMS_TO_TICKS(100))
#define IO_WR(p, n) usb_serial_jtag_write_bytes((const char *)(p), (n), pdMS_TO_TICKS(100))
static void io_init(void) {
  usb_serial_jtag_driver_config_t cfg = { .tx_buffer_size = 8192, .rx_buffer_size = 8192 };
  usb_serial_jtag_driver_install(&cfg);
}
#else
#include "driver/uart.h"
#define IO_RD(p, n) uart_read_bytes(UART_NUM_0, (p), (n), pdMS_TO_TICKS(100))
#define IO_WR(p, n) uart_write_bytes(UART_NUM_0, (const char *)(p), (n))
static void io_init(void) {
  uart_config_t cfg = { .baud_rate = 921600, .data_bits = UART_DATA_8_BITS, .stop_bits = UART_STOP_BITS_1,
                        .source_clk = UART_SCLK_DEFAULT };
  uart_driver_install(UART_NUM_0, 8192, 8192, 0, NULL, 0);
  uart_param_config(UART_NUM_0, &cfg);
}
#endif

enum { CMD_PING = 1, CMD_ALLOC, CMD_FREE, CMD_WRITE, CMD_READ, CMD_EXEC, CMD_RESET };
enum { CAP_DATA = 0, CAP_EXEC = 1, CAP_PSRAM = 2 };
enum { RPC_MAX_PAYLOAD = 4200, MAX_BUFS = 256, MAX_ARGS = 64, IRAM_POOL_SIZE = 65536 };

typedef struct __attribute__((packed)) { uint8_t m[2], cmd, flags; uint16_t seq; uint32_t len; } rpc_hdr_t;
typedef struct { uint8_t used, caps; uint32_t size; void *ptr; } rpc_buf_t;

static rpc_buf_t g_bufs[MAX_BUFS];
static uint32_t IRAM_ATTR g_iram_pool[IRAM_POOL_SIZE / 4];
static uint8_t g_rx[sizeof(rpc_hdr_t) + RPC_MAX_PAYLOAD];
static uint8_t g_tx[sizeof(rpc_hdr_t) + RPC_MAX_PAYLOAD + 4];
#define RPC_TX_BODY (g_tx + sizeof(rpc_hdr_t))

#ifdef TINYGRAD_HAS_SMP
static volatile struct { void (*fn)(const uint32_t *, int); const uint32_t *args; } g_job;
static TaskHandle_t g_c0_task, g_c1_task;
static void core1_worker(void *arg) {
  (void)arg;
  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    g_job.fn(g_job.args, 1);
    xTaskNotifyGive(g_c0_task);
  }
}
#endif

static void io_read(uint8_t *dst, size_t n) {
  for (size_t got = 0; got < n;) {
    int r = IO_RD(dst + got, n - got);
    if (r > 0) got += (size_t)r;
  }
}

static void send_frame(uint8_t cmd, uint8_t flags, uint16_t seq, const void *payload, uint32_t len) {
  rpc_hdr_t h = { {'T', 'G'}, cmd, flags, seq, len };
  memcpy(g_tx, &h, sizeof(h));
  if (len && payload != RPC_TX_BODY) memcpy(RPC_TX_BODY, payload, len);
  uint32_t crc = esp_rom_crc32_le(0, g_tx, sizeof(h) + len);
  memcpy(g_tx + sizeof(h) + len, &crc, 4);
  for (size_t sent = 0, total = sizeof(h) + len + 4; sent < total;) {
    int w = IO_WR(g_tx + sent, total - sent);
    if (w > 0) sent += (size_t)w;
  }
}

static void send_err(uint8_t cmd, uint16_t seq, uint8_t code, const char *msg) {
  send_frame(cmd, code, seq, msg, strlen(msg));
}

/* Xtensa IRAM requires 32-bit aligned accesses; data RAM uses memcpy. */
static void buf_rw(rpc_buf_t *b, uint32_t off, uint8_t *buf, uint32_t len, int write) {
  if (b->caps != CAP_EXEC) {
    if (write) memcpy((uint8_t *)b->ptr + off, buf, len);
    else memcpy(buf, (uint8_t *)b->ptr + off, len);
    return;
  }
  for (uint32_t i = 0; i < len; i++) {
    uintptr_t a = (uintptr_t)b->ptr + off + i;
    volatile uint32_t *wp = (volatile uint32_t *)(a & ~(uintptr_t)3);
    uint32_t sh = (a & 3u) * 8u;
    if (write) *wp = (*wp & ~(0xFFu << sh)) | ((uint32_t)buf[i] << sh);
    else buf[i] = (uint8_t)(*wp >> sh);
  }
}

static rpc_buf_t *get_buf(uint32_t id) {
  return (id >= 1 && id <= MAX_BUFS && g_bufs[id - 1].used) ? &g_bufs[id - 1] : NULL;
}

static void free_buf(rpc_buf_t *b) {
  if (!b || !b->used) return;
  if (b->caps != CAP_EXEC) heap_caps_free(b->ptr);
  b->used = 0;
}

void *tinygrad_rpc_buf(uint32_t id, uint32_t *size) {
  rpc_buf_t *b = get_buf(id);
  if (!b || b->caps == CAP_EXEC) return NULL;
  if (size) *size = b->size;
  return b->ptr;
}

__attribute__((weak)) void tinygrad_rpc_ext_reset(void) {}

__attribute__((weak)) int tinygrad_rpc_ext(uint8_t cmd, const uint8_t *p, uint32_t len,
                                           uint8_t *resp, uint32_t cap, uint32_t *resp_len) {
  (void)cmd; (void)p; (void)len; (void)resp; (void)cap; (void)resp_len;
  return -1;
}

static void *iram_pool_alloc(uint32_t sz) {
  uintptr_t base = (uintptr_t)g_iram_pool;
  for (uint32_t cand = 0, next; cand + sz <= IRAM_POOL_SIZE; cand = next) {
    next = cand;
    for (int i = 0; i < MAX_BUFS; i++) {
      if (!g_bufs[i].used || g_bufs[i].caps != CAP_EXEC) continue;
      uint32_t lo = (uint32_t)((uintptr_t)g_bufs[i].ptr - base);
      uint32_t hi = lo + g_bufs[i].size;
      if (cand < hi && lo < cand + sz && hi > next) next = (hi + 15u) & ~15u;
    }
    if (next == cand) return (void *)(base + cand);
  }
  return NULL;
}

static void handle_cmd(uint8_t cmd, uint16_t seq, const uint8_t *p, uint32_t len) {
  uint32_t u[4] = {0};
  if (len >= 4) memcpy(u, p, len < 16 ? len : 16);
  rpc_buf_t *b = (len >= 4) ? get_buf(u[0]) : NULL;
  switch (cmd) {
    case CMD_PING: {
      uint32_t iram_used = 0;
      for (int i = 0; i < MAX_BUFS; i++) if (g_bufs[i].used && g_bufs[i].caps == CAP_EXEC) iram_used += g_bufs[i].size;
      uint32_t info[6] = {
        1, (uint32_t)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
        (uint32_t)heap_caps_get_free_size(MALLOC_CAP_SPIRAM), IRAM_POOL_SIZE - iram_used,
#ifdef TINYGRAD_HAS_SMP
        2,
#else
        1,
#endif
        CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ,
      };
      send_frame(cmd, 0, seq, info, sizeof(info));
      return;
    }
    case CMD_RESET:
      for (int i = 0; i < MAX_BUFS; i++) free_buf(&g_bufs[i]);
      tinygrad_rpc_ext_reset();
      send_frame(cmd, 0, seq, NULL, 0);
      return;
    case CMD_FREE:
      free_buf(b);
      send_frame(cmd, 0, seq, NULL, 0);
      return;
    case CMD_ALLOC: {
      if (len < 8) { send_err(cmd, seq, 1, "bad alloc"); return; }
      int slot = -1;
      for (int i = 0; i < MAX_BUFS && slot < 0; i++) if (!g_bufs[i].used) slot = i;
      if (slot < 0) { send_err(cmd, seq, 2, "full"); return; }
      uint32_t sz = u[0] ? ((u[0] + 15u) & ~15u) : 16u;
      uint32_t cap = (u[1] == CAP_PSRAM ? MALLOC_CAP_SPIRAM : MALLOC_CAP_INTERNAL) | MALLOC_CAP_8BIT;
      void *ptr = (u[1] == CAP_EXEC) ? iram_pool_alloc(sz) : heap_caps_aligned_alloc(16, sz, cap);
      if (!ptr && u[1] == CAP_DATA) ptr = heap_caps_aligned_alloc(16, sz, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
      if (!ptr) { send_err(cmd, seq, 3, "oom"); return; }
      g_bufs[slot] = (rpc_buf_t){ 1, (uint8_t)u[1], sz, ptr };
      uint32_t out[2] = { (uint32_t)(slot + 1), (uint32_t)(uintptr_t)ptr };
      send_frame(cmd, 0, seq, out, sizeof(out));
      return;
    }
    case CMD_WRITE:
      if (len < 8 || !b || u[1] + (len - 8) > b->size) { send_err(cmd, seq, 4, "write oob"); return; }
      buf_rw(b, u[1], (uint8_t *)(p + 8), len - 8, 1);
      send_frame(cmd, 0, seq, NULL, 0);
      return;
    case CMD_READ:
      if (len < 12 || !b || u[1] + u[2] > b->size || u[2] > RPC_MAX_PAYLOAD) { send_err(cmd, seq, 4, "read oob"); return; }
      buf_rw(b, u[1], RPC_TX_BODY, u[2], 0);
      send_frame(cmd, 0, seq, RPC_TX_BODY, u[2]);
      return;
    case CMD_EXEC: {
      if (len < 16 || !b || b->caps != CAP_EXEC || u[1] >= b->size || u[2] > MAX_ARGS || len < 16 + u[2] * 4) {
        send_err(cmd, seq, 5, "bad exec");
        return;
      }
      uint32_t kargs[MAX_ARGS];
      if (u[2]) memcpy(kargs, p + 16, u[2] * 4);
      __asm__ volatile("isync; dsync" ::: "memory");
#ifdef TINYGRAD_HAS_ESP_CACHE
      (void)esp_cache_msync(b->ptr, b->size, ESP_CACHE_MSYNC_FLAG_DIR_C2M | ESP_CACHE_MSYNC_FLAG_UNALIGNED);
#endif
      void (*entry)(const uint32_t *, int) = (void (*)(const uint32_t *, int))((uintptr_t)b->ptr + u[1]);
      uint32_t ncores = u[3] > 1 ? 2 : 1;
      int64_t t0 = esp_timer_get_time();
#ifdef TINYGRAD_HAS_SMP
      if (ncores == 2 && g_c1_task) {
        g_job.fn = entry;
        g_job.args = kargs;
        __asm__ volatile("memw" ::: "memory");
        xTaskNotifyGive(g_c1_task);
        entry(kargs, 0);
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
      } else {
        for (uint32_t g = 0; g < ncores; g++) entry(kargs, (int)g);
      }
#else
      for (uint32_t g = 0; g < ncores; g++) entry(kargs, (int)g);
#endif
      int64_t dt = esp_timer_get_time() - t0;
      struct __attribute__((packed)) { int32_t st; uint64_t us; } out = { 0, (uint64_t)(dt > 0 ? dt : 0) };
      send_frame(cmd, 0, seq, &out, sizeof(out));
      return;
    }
    default: {
      uint32_t rlen = 0;
      int st = tinygrad_rpc_ext(cmd, p, len, RPC_TX_BODY, RPC_MAX_PAYLOAD, &rlen);
      if (st < 0) send_err(cmd, seq, 0xFF, "unknown cmd");
      else send_frame(cmd, (uint8_t)st, seq, RPC_TX_BODY, rlen);
    }
  }
}

void app_main(void) {
  io_init();
#ifdef TINYGRAD_HAS_SMP
  g_c0_task = xTaskGetCurrentTaskHandle();
  xTaskCreatePinnedToCore(core1_worker, "tg1", 8192, NULL, uxTaskPriorityGet(NULL), &g_c1_task, 1);
#endif
  for (;;) {
    g_rx[0] = g_rx[1] = 0;
    while (g_rx[0] != 'T' || g_rx[1] != 'G') { g_rx[0] = g_rx[1]; io_read(g_rx + 1, 1); }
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
