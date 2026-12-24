/* tinygrad ESP32-S3 Binary RPC Server (ESP-IDF 5.x): memory of the board, by its addresses, and calls of functions in it
 * Frame: 'T','G' | cmd(u8) | flags(u8) | seq(u16 LE) | len(u32 LE) | payload | crc32(u32 LE) */
#include <stdint.h>
#include <string.h>
#include "sdkconfig.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "../../esp32s3_smp.h"
#include "esp_heap_caps.h"
#include "esp_memory_utils.h"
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

enum { CMD_PING = 1, CMD_ALLOC, CMD_FREE, CMD_WRITE, CMD_READ, CMD_EXEC, CMD_RESET, CMD_TELEMETRY };
enum { VERSION = 2, RPC_MAX_PAYLOAD = 4200, SECTOR = 4096, BLOCK = 65536, MAX_BUFS = 1024, MAX_ARGS = 64 };

typedef struct __attribute__((packed)) { uint8_t m[2], cmd, flags; uint16_t seq; uint32_t len; } rpc_hdr_t;

static void *g_bufs[MAX_BUFS]; /* to free them all */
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

/* Programs that are too large for the internal memory run from the partition "code", their constants can be there too. All of it is mapped once: ptr is
 * for instructions, the same pages are at g_flash for data. */
#ifdef TINYGRAD_HAS_FLASH
static const esp_partition_t *g_part;
static uint8_t *g_flash;
static uint32_t flash_map(void) {
  const void *ptr;
  esp_partition_mmap_handle_t map;
  if (!g_flash && (g_part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "code")) &&
      esp_partition_mmap(g_part, 0, g_part->size, ESP_PARTITION_MMAP_INST, &ptr, &map) == ESP_OK)
    g_flash = (uint8_t *)((uintptr_t)ptr - SOC_IRAM0_CACHE_ADDRESS_LOW + SOC_DRAM0_CACHE_ADDRESS_LOW);
  return g_flash ? g_part->size : 0;
}
static int is_flash(uint32_t at) { return g_flash && at - (uint32_t)g_flash < g_part->size; }
/* ESP-IDF forgets the old contents in one of the two caches only */
static void flash_forget(uint8_t *at, uint32_t size) {
  esp_cache_msync(at - SOC_DRAM0_CACHE_ADDRESS_LOW + SOC_IRAM0_CACHE_ADDRESS_LOW, size, ESP_CACHE_MSYNC_FLAG_DIR_M2C | ESP_CACHE_MSYNC_FLAG_TYPE_INST);
  esp_cache_msync(at, size, ESP_CACHE_MSYNC_FLAG_DIR_M2C | ESP_CACHE_MSYNC_FLAG_TYPE_DATA);
}
/* one sector. Flash is slow to write, and does not last forever: what is there already stays. A block of 64 KB is erased much faster than its sectors one
 * by one. The host gives each program blocks of its own and writes them from the start: if the first sector of one changes, all of it is erased */
static int flash_write(uint32_t at, const uint8_t *buf, uint32_t len) {
  const uint32_t off = at - (uint32_t)g_flash, *now = (const uint32_t *)at, size = off % BLOCK ? SECTOR : BLOCK;
  if (off % SECTOR || len > SECTOR) return 0;
  if (!memcmp(now, buf, len)) return 1;
  int erased = 0;
  while (erased < SECTOR / 4 && now[erased] == 0xFFFFFFFFu) erased++;
  if (erased < SECTOR / 4) {
    if (esp_partition_erase_range(g_part, off, size) != ESP_OK) return 0;
    flash_forget((uint8_t *)at, size);
  }
  if (esp_partition_write(g_part, off, buf, len) != ESP_OK) return 0;
  flash_forget((uint8_t *)at, SECTOR);
  return !memcmp(now, buf, len);
}
/* the next run finds nothing in the caches: neither the flash partition nor a buffer in PSRAM, whatever was asked for when it was allocated */
static int forget_all(void) {
  int ok = 1;
  for (uint32_t off = 0, size = flash_map(); off < size; off += BLOCK) flash_forget(g_flash + off, BLOCK);
  for (int i = 0; i < MAX_BUFS; i++) if (g_bufs[i] && esp_ptr_external_ram(g_bufs[i]))
    ok &= esp_cache_msync(g_bufs[i], heap_caps_get_allocated_size(g_bufs[i]),
                          ESP_CACHE_MSYNC_FLAG_DIR_C2M | ESP_CACHE_MSYNC_FLAG_INVALIDATE | ESP_CACHE_MSYNC_FLAG_UNALIGNED) == ESP_OK;
  return ok;
}
#else
static uint8_t *g_flash;
static uint32_t flash_map(void) { return 0; }
static int is_flash(uint32_t at) { (void)at; return 0; }
static int flash_write(uint32_t at, const uint8_t *buf, uint32_t len) { (void)at; (void)buf; (void)len; return 0; }
static int forget_all(void) { return 0; }
#endif

/* FreeRTOS fills a new stack with 0xA5 and counts how much of that is left: the least that was ever free, since the start. Filled again, it is the least
 * since then. The 128 bytes below the stack pointer stay, the registers of the caller are saved there */
static uint8_t *g_stack_top;
static void stack_usage(uint32_t out[2]) {
  uint8_t *low = pxTaskGetStackStart(NULL), *sp;
  uint32_t unused = uxTaskGetStackHighWaterMark(NULL);
  out[0] = (uint32_t)(g_stack_top - low) - unused;
  out[1] = unused;
  __asm__ volatile("mov %0, a1" : "=r"(sp));
  for (volatile uint8_t *p = low; p < sp - 128; p++) *p = 0xA5;
}

static void free_buf(void **b) {
  heap_caps_free(*b);
  *b = NULL;
}

__attribute__((weak)) void tinygrad_rpc_ext_reset(void) {}

__attribute__((weak)) int tinygrad_rpc_ext(uint8_t cmd, const uint8_t *p, uint32_t len,
                                           uint8_t *resp, uint32_t cap, uint32_t *resp_len) {
  (void)cmd; (void)p; (void)len; (void)resp; (void)cap; (void)resp_len;
  return -1;
}

static void handle_cmd(uint8_t cmd, uint16_t seq, const uint8_t *p, uint32_t len) {
  uint32_t u[3] = {0};
  memcpy(u, p, len < sizeof(u) ? len : sizeof(u));
  switch (cmd) {
    case CMD_PING: {
#ifdef TINYGRAD_HAS_APP_DESC
      if (len) {  /* which firmware is this: the sha256 of its ELF, that is in the image too */
        send_frame(cmd, 0, seq, esp_app_get_description()->app_elf_sha256, 32);
        return;
      }
#endif
      uint32_t flash_size = flash_map(), info[6] = {
        VERSION, (uint32_t)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT), (uint32_t)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
        (uint32_t)g_flash, flash_size, CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ,
      };
      send_frame(cmd, 0, seq, info, sizeof(info));
      return;
    }
    case CMD_RESET:
      for (int i = 0; i < MAX_BUFS; i++) free_buf(&g_bufs[i]);
      tinygrad_rpc_ext_reset();
      send_frame(cmd, 0, seq, NULL, 0);
      return;
    case CMD_ALLOC: {  /* size, alignment, 1 for PSRAM. Without it the internal memory, as long as there is some */
      int slot = 0;
      while (slot < MAX_BUFS && g_bufs[slot]) slot++;
      if (slot == MAX_BUFS) { send_err(cmd, seq, 2, "full"); return; }
      if (u[0] > 0xFFFFFFF0u) { send_err(cmd, seq, 3, "oom"); return; }
      uint32_t sz = u[0] ? (u[0] + 15u) & ~15u : 16u;
      void *ptr = u[2] ? NULL : heap_caps_aligned_alloc(u[1], sz, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
      if (!ptr) ptr = heap_caps_aligned_alloc(u[1], sz, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
      if (!ptr) { send_err(cmd, seq, 3, "oom"); return; }
      g_bufs[slot] = ptr;
      send_frame(cmd, 0, seq, &ptr, 4);
      return;
    }
    case CMD_FREE:  /* address */
      for (int i = 0; i < MAX_BUFS; i++) if (u[0] && (uint32_t)g_bufs[i] == u[0]) free_buf(&g_bufs[i]);
      send_frame(cmd, 0, seq, NULL, 0);
      return;
    case CMD_WRITE:  /* address, the bytes */
      if (len < 4) { send_err(cmd, seq, 4, "bad write"); return; }
      if (!is_flash(u[0])) memcpy((void *)u[0], p + 4, len - 4);
      else if (!flash_write(u[0], p + 4, len - 4)) { send_err(cmd, seq, 8, "flash write"); return; }
      send_frame(cmd, 0, seq, NULL, 0);
      return;
    case CMD_READ:  /* address, size */
      if (len < 8 || u[1] > RPC_MAX_PAYLOAD) { send_err(cmd, seq, 4, "bad read"); return; }
      send_frame(cmd, 0, seq, (const void *)u[0], u[1]);
      return;
    case CMD_EXEC: {  /* address of the function, 2 for both cores, its arguments. The answer is the time in us */
      if (len < 8 || (len - 8) / 4 > MAX_ARGS) { send_err(cmd, seq, 5, "bad exec"); return; }
      uintptr_t kargs[MAX_ARGS + 1];
      memcpy(kargs, p + 8, len - 8);
      kargs[(len - 8) / 4] = (uintptr_t)_tg_run2;  /* a whole model is one call, and uses the second core only for some of its kernels */
      __asm__ volatile("dsync; isync" ::: "memory");  /* it may have been written just now */
      void (*entry)(const uintptr_t *, int) = (void (*)(const uintptr_t *, int))u[0];
      int64_t us = esp_timer_get_time();
      if (u[1] == 2) _tg_run2(entry, kargs);
      else entry(kargs, 0);
      us = esp_timer_get_time() - us;
      send_frame(cmd, 0, seq, &us, sizeof(us));
      return;
    }
    /* since the last time: bytes of the stack that were in use at most and that were left, and the least that was free in the internal memory and in
     * PSRAM. Then it empties the caches */
    case CMD_TELEMETRY: {
      uint32_t info[4] = {0, 0, (uint32_t)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
                          (uint32_t)heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM)};
      stack_usage(info);
      heap_caps_monitor_local_minimum_free_size_start();  /* again from what is free now */
      if (!forget_all()) { send_err(cmd, seq, 9, "telemetry"); return; }
      send_frame(cmd, 0, seq, info, sizeof(info));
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
  g_stack_top = __builtin_frame_address(0);
  /* it keeps some memory for itself. Later that would be behind a model, and stay there: no place for a large one is left */
  heap_caps_monitor_local_minimum_free_size_start();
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
