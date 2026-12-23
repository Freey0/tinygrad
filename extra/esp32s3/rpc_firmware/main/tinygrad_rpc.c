/* tinygrad ESP32-S3 Binary RPC Server (ESP-IDF 5.x)
 * Frame: 'T','G' | cmd(u8) | flags(u8) | seq(u16 LE) | len(u32 LE) | payload | crc32(u32 LE) */
#include <stdint.h>
#include <string.h>
#include "sdkconfig.h"
#include "freertos/FreeRTOS.h"
#include "../../esp32s3_smp.h"
#include "esp_attr.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_rom_crc.h"
#if defined(__has_include) && __has_include("esp_cache.h")
#include "esp_cache.h"
#define TINYGRAD_HAS_ESP_CACHE 1
#endif
#if defined(__has_include) && __has_include("esp_partition.h")
#include "esp_partition.h"
#include "soc/ext_mem_defs.h"
#define TINYGRAD_HAS_FLASH 1
#endif
#if defined(__has_include) && __has_include("esp_app_desc.h")
#include "esp_app_desc.h"
#define TINYGRAD_HAS_APP_DESC 1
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
enum { CAP_DATA = 0, CAP_EXEC = 1, CAP_PSRAM = 2, CAP_FLASH = 3 };
enum { RPC_MAX_PAYLOAD = 4200, SECTOR = 4096, BLOCK = 65536, MAX_BUFS = 256, MAX_ARGS = 64, IRAM_POOL_SIZE = 65536 };

typedef struct __attribute__((packed)) { uint8_t m[2], cmd, flags; uint16_t seq; uint32_t len; } rpc_hdr_t;
typedef struct { uint8_t used, caps; uint32_t size; void *ptr; } rpc_buf_t;

static rpc_buf_t g_bufs[MAX_BUFS];
static uint32_t IRAM_ATTR g_iram_pool[IRAM_POOL_SIZE / 4];
static uint8_t g_rx[sizeof(rpc_hdr_t) + RPC_MAX_PAYLOAD];
static uint8_t g_tx[sizeof(rpc_hdr_t) + RPC_MAX_PAYLOAD + 4];
#define RPC_TX_BODY (g_tx + sizeof(rpc_hdr_t))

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

/* Programs that are too large for the IRAM run from the partition "code", their constants can be there too. All of it is one buffer, mapped once: ptr is
 * for instructions. Data has to be read through the other bus, that has the same pages at FLASH_DATA(ptr). */
#ifdef TINYGRAD_HAS_FLASH
#define FLASH_DATA(p) ((uint8_t *)((uintptr_t)(p) - SOC_IRAM0_CACHE_ADDRESS_LOW + SOC_DRAM0_CACHE_ADDRESS_LOW))
static const esp_partition_t *g_flash;
static void *flash_map(uint32_t *size) {
  static const void *ptr;
  static esp_partition_mmap_handle_t map;
  if (!g_flash) g_flash = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "code");
  if (!g_flash || (!ptr && esp_partition_mmap(g_flash, 0, g_flash->size, ESP_PARTITION_MMAP_INST, &ptr, &map) != ESP_OK)) return NULL;
  *size = g_flash->size;
  return (void *)ptr;
}
/* ESP-IDF forgets the old contents in one of the two caches only */
static void flash_forget(uint8_t *ptr, uint32_t off, uint32_t size) {
  esp_cache_msync(ptr + off, size, ESP_CACHE_MSYNC_FLAG_DIR_M2C | ESP_CACHE_MSYNC_FLAG_TYPE_INST);
  esp_cache_msync(FLASH_DATA(ptr) + off, size, ESP_CACHE_MSYNC_FLAG_DIR_M2C | ESP_CACHE_MSYNC_FLAG_TYPE_DATA);
}
/* one sector. Flash is slow to write, and does not last forever: what is there already stays. A block of 64 KB is erased much faster than its sectors one
 * by one. The host gives each program blocks of its own and writes them from the start: if the first sector of one changes, all of it is erased */
static int flash_write(uint8_t *ptr, uint32_t off, const uint8_t *buf, uint32_t len) {
  if (off % SECTOR || len > SECTOR) return 0;
  const uint32_t *now = (const uint32_t *)(FLASH_DATA(ptr) + off), size = off % BLOCK ? SECTOR : BLOCK;
  if (!memcmp(now, buf, len)) return 1;
  int erased = 0;
  while (erased < SECTOR / 4 && now[erased] == 0xFFFFFFFFu) erased++;
  if (erased < SECTOR / 4) {
    if (esp_partition_erase_range(g_flash, off, size) != ESP_OK) return 0;
    flash_forget(ptr, off, size);
  }
  if (esp_partition_write(g_flash, off, buf, len) != ESP_OK) return 0;
  flash_forget(ptr, off, SECTOR);
  return !memcmp(now, buf, len);
}
#else
#define FLASH_DATA(p) ((uint8_t *)(p))
static void *flash_map(uint32_t *size) { (void)size; return NULL; }
static int flash_write(uint8_t *ptr, uint32_t off, const uint8_t *buf, uint32_t len) { (void)ptr; (void)off; (void)buf; (void)len; return 0; }
#endif

/* Xtensa IRAM requires 32-bit aligned accesses; data RAM uses memcpy. */
static void buf_rw(rpc_buf_t *b, uint32_t off, uint8_t *buf, uint32_t len, int write) {
  if (b->caps != CAP_EXEC) {
    uint8_t *at = (b->caps == CAP_FLASH ? FLASH_DATA(b->ptr) : (uint8_t *)b->ptr) + off;
    if (write) memcpy(at, buf, len);
    else memcpy(buf, at, len);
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
  if (b->caps != CAP_EXEC && b->caps != CAP_FLASH) heap_caps_free(b->ptr);
  b->used = 0;
}

void *tinygrad_rpc_buf(uint32_t id, uint32_t *size) {
  rpc_buf_t *b = get_buf(id);
  if (!b || b->caps == CAP_EXEC || b->caps == CAP_FLASH) return NULL;
  if (size) *size = b->size;
  return b->ptr;
}

__attribute__((weak)) void tinygrad_rpc_ext_reset(void) {}

__attribute__((weak)) int tinygrad_rpc_ext(uint8_t cmd, const uint8_t *p, uint32_t len,
                                           uint8_t *resp, uint32_t cap, uint32_t *resp_len) {
  (void)cmd; (void)p; (void)len; (void)resp; (void)cap; (void)resp_len;
  return -1;
}

static void handle_cmd(uint8_t cmd, uint16_t seq, const uint8_t *p, uint32_t len) {
  uint32_t u[4] = {0};
  if (len >= 4) memcpy(u, p, len < 16 ? len : 16);
  rpc_buf_t *b = (len >= 4) ? get_buf(u[0]) : NULL;
  switch (cmd) {
    case CMD_PING: {
#ifdef TINYGRAD_HAS_APP_DESC
      if (len) {  /* which firmware is this: the sha256 of its ELF, that is in the image too */
        send_frame(cmd, 0, seq, esp_app_get_description()->app_elf_sha256, 32);
        return;
      }
#endif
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
      if (u[0] > 0xFFFFFFF0u) { send_err(cmd, seq, 3, "oom"); return; }
      uint32_t sz = u[0] ? ((u[0] + 15u) & ~15u) : 16u;
      uint32_t cap = (u[1] == CAP_PSRAM ? MALLOC_CAP_SPIRAM : MALLOC_CAP_INTERNAL) | MALLOC_CAP_8BIT;
      void *ptr = NULL;
      if (u[1] == CAP_EXEC || u[1] == CAP_FLASH) {
        int taken = 0;
        for (int i = 0; i < MAX_BUFS; i++) if (g_bufs[i].used && g_bufs[i].caps == u[1]) taken = 1;
        if (taken) ptr = NULL;
        else if (u[1] == CAP_FLASH) ptr = flash_map(&sz);  /* always all of it */
        else if (sz <= IRAM_POOL_SIZE) ptr = g_iram_pool;
      } else {
        // PSRAM has a cache with lines of 64 bytes: a model whose tensors start in the middle of one is up to 7% slower
        ptr = heap_caps_aligned_alloc(u[1] == CAP_PSRAM ? 64 : 16, sz, cap);
        if (!ptr && u[1] == CAP_DATA) ptr = heap_caps_aligned_alloc(64, sz, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
      }
      if (!ptr) { send_err(cmd, seq, 3, "oom"); return; }
      g_bufs[slot] = (rpc_buf_t){ 1, (uint8_t)u[1], sz, ptr };
      uint32_t out[3] = { (uint32_t)(slot + 1), (uint32_t)(uintptr_t)ptr, sz };
      send_frame(cmd, 0, seq, out, u[1] == CAP_FLASH ? 12 : 8);
      return;
    }
    case CMD_WRITE:
      if (len < 8 || !b || u[1] > b->size || (len - 8) > b->size - u[1]) { send_err(cmd, seq, 4, "write oob"); return; }
      if (b->caps != CAP_FLASH) buf_rw(b, u[1], (uint8_t *)(p + 8), len - 8, 1);
      else if (!flash_write(b->ptr, u[1], p + 8, len - 8)) { send_err(cmd, seq, 8, "flash write"); return; }
      send_frame(cmd, 0, seq, NULL, 0);
      return;
    case CMD_READ:
      if (len < 12 || !b || u[1] > b->size || u[2] > b->size - u[1] || u[2] > RPC_MAX_PAYLOAD) { send_err(cmd, seq, 4, "read oob"); return; }
      buf_rw(b, u[1], RPC_TX_BODY, u[2], 0);
      send_frame(cmd, 0, seq, RPC_TX_BODY, u[2]);
      return;
    case CMD_EXEC: {
      if (len < 16 || !b || (b->caps != CAP_EXEC && b->caps != CAP_FLASH) || u[1] >= b->size || u[2] > MAX_ARGS || u[3] > 2 || len < 16 + u[2] * 4) {
        send_err(cmd, seq, 5, "bad exec");
        return;
      }
      uintptr_t kargs[MAX_ARGS + 1];
      if (u[2]) memcpy(kargs, p + 16, u[2] * 4);
      kargs[u[2]] = (uintptr_t)_tg_run2;  /* a whole model is one call, and uses the second core only for some of its kernels */
      __asm__ volatile("isync; dsync" ::: "memory");
#ifdef TINYGRAD_HAS_ESP_CACHE
      if (b->caps == CAP_EXEC) (void)esp_cache_msync(b->ptr, b->size, ESP_CACHE_MSYNC_FLAG_DIR_C2M | ESP_CACHE_MSYNC_FLAG_UNALIGNED);
#endif
      void (*entry)(const uintptr_t *, int) = (void (*)(const uintptr_t *, int))((uintptr_t)b->ptr + u[1]);
      int64_t t0 = esp_timer_get_time();
      if (u[3] == 2) _tg_run2(entry, kargs);
      else entry(kargs, 0);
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
