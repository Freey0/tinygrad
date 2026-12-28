/* Runs the RPC firmware (extra/esp32s3/rpc_firmware/main/tinygrad_rpc.c) on QEMU's esp32s3 machine without ESP-IDF:
 * the startup code and the few ESP-IDF functions that it calls. */
#include <stdint.h>
#include <stddef.h>
#define REG(a) (*(volatile uint32_t *)(a))

/* reset: a register window, the FPU and PIE coprocessors, a stack. The vectors spill and fill windows, any other exception ends QEMU */
__asm__(
  ".section .vectors,\"ax\"\n .literal_position\n .global _start\n .global _vectors\n"
  ".macro fault at, code\n .org _vectors+\\at\n movi a3, \\code\n movi a2, 1\n simcall\n .endm\n"
  ".align 1024\n _vectors:\n"
  " s32e a0,a5,-16\n s32e a1,a5,-12\n s32e a2,a5,-8\n s32e a3,a5,-4\n rfwo\n"
  ".org _vectors+0x40\n l32e a0,a5,-16\n l32e a1,a5,-12\n l32e a2,a5,-8\n l32e a3,a5,-4\n rfwu\n"
  ".org _vectors+0x80\n s32e a0,a9,-16\n l32e a0,a1,-12\n s32e a1,a9,-12\n s32e a2,a9,-8\n s32e a3,a9,-4\n"
  " s32e a4,a0,-32\n s32e a5,a0,-28\n s32e a6,a0,-24\n s32e a7,a0,-20\n rfwo\n"
  ".org _vectors+0xc0\n l32e a0,a9,-16\n l32e a1,a9,-12\n l32e a2,a9,-8\n l32e a7,a1,-12\n l32e a3,a9,-4\n"
  " l32e a4,a7,-32\n l32e a5,a7,-28\n l32e a6,a7,-24\n l32e a7,a7,-20\n rfwu\n"
  ".org _vectors+0x100\n s32e a0,a13,-16\n l32e a0,a1,-12\n s32e a1,a13,-12\n s32e a2,a13,-8\n s32e a3,a13,-4\n s32e a4,a0,-48\n"
  " s32e a5,a0,-44\n s32e a6,a0,-40\n s32e a7,a0,-36\n s32e a8,a0,-32\n s32e a9,a0,-28\n s32e a10,a0,-24\n s32e a11,a0,-20\n rfwo\n"
  ".org _vectors+0x140\n l32e a0,a13,-16\n l32e a1,a13,-12\n l32e a2,a13,-8\n l32e a11,a1,-12\n l32e a3,a13,-4\n l32e a4,a11,-48\n"
  " l32e a5,a11,-44\n l32e a6,a11,-40\n l32e a7,a11,-36\n l32e a8,a11,-32\n l32e a9,a11,-28\n l32e a10,a11,-24\n l32e a11,a11,-20\n rfwu\n"
  ".org _vectors+0x240\n wsr.excsave5 a2\n movi a2,0\n wsr.intenable a2\n rsync\n rsr.excsave5 a2\n rfi 5\n"  /* the wake up timer of uart_read_bytes */
  " fault 0x280, 81\n fault 0x300, 82\n fault 0x340, 82\n fault 0x3c0, 83\n"
  ".org _vectors+0x400\n _start:\n movi a2,0\n wsr.windowbase a2\n rsync\n movi a2,1\n wsr.windowstart a2\n rsync\n"
  " movi a2,_vectors\n wsr.vecbase a2\n movi a2,0x40020\n wsr.ps a2\n rsync\n movi a2,9\n wsr.cpenable a2\n rsync\n"
  /* a frame of its own: a window that is spilled looks for the stack pointer of the caller 12 bytes below its own */
  " movi a2,_stack\n addi a1,a2,-64\n addi a3,a1,-16\n s32i a2,a3,4\n movi a0,0\n movi a8,shim_main\n callx8 a8\n .text\n");

static uint32_t ccount(void) { uint32_t r; __asm__ volatile("rsr.ccount %0" : "=r"(r)); return r; }

/* sdkconfig.h, esp_timer.h, esp_rom_crc.h. QEMU counts the cycles of the crystal, whatever the clock registers say */
#define CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ 40
static int64_t esp_timer_get_time(void) {
  static uint32_t last; static int64_t total;
  uint32_t now = ccount();
  total += now - last; last = now;
  return total / CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ;
}
static uint32_t esp_rom_crc32_le(uint32_t crc, const uint8_t *p, uint32_t n) {
  static uint32_t t[256];
  if (!t[1]) for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & -(c & 1)); t[i] = c; }
  for (crc = ~crc; n--; p++) crc = (crc >> 8) ^ t[(crc ^ *p) & 0xFF];
  return ~crc;
}

/* esp_heap_caps.h: first fit in the internal RAM left over by the firmware, or in the PSRAM */
enum { MALLOC_CAP_INTERNAL = 1, MALLOC_CAP_SPIRAM = 2, MALLOC_CAP_8BIT = 4, MAX_BLOCKS = 1024 };
#define PSRAM_BASE 0x3C000000u
#define FLASH_SIZE 0x100000u /* the end of the PSRAM, see below */
extern char _heap_start[], _heap_end[];
static struct { uint32_t at, size; } g_blocks[MAX_BLOCKS];
static void pool(uint32_t caps, uint32_t *lo, uint32_t *hi) {
  *lo = caps & MALLOC_CAP_SPIRAM ? PSRAM_BASE : (uint32_t)_heap_start;
  *hi = caps & MALLOC_CAP_SPIRAM ? PSRAM_BASE + PSRAM_SIZE - FLASH_SIZE : (uint32_t)_heap_end;
}
static size_t heap_caps_get_free_size(uint32_t caps) {
  uint32_t lo, hi, n;
  pool(caps, &lo, &hi);
  n = hi - lo;
  for (int i = 0; i < MAX_BLOCKS; i++) if (g_blocks[i].size && g_blocks[i].at >= lo && g_blocks[i].at < hi) n -= g_blocks[i].size;
  return n;
}
static uint32_t g_min_free[2] = {~0u, ~0u}; /* internal, PSRAM */
static size_t heap_caps_get_minimum_free_size(uint32_t caps) { return g_min_free[!!(caps & MALLOC_CAP_SPIRAM)]; }
static void *heap_caps_aligned_alloc(size_t align, size_t size, uint32_t caps) {
  uint32_t lo, hi, at, next;
  int slot = 0;
  while (slot < MAX_BLOCKS && g_blocks[slot].size) slot++;
  pool(caps, &lo, &hi);
  if (!align || align & (align - 1) || slot == MAX_BLOCKS || size > hi - lo) return NULL;
  for (at = lo;; at = next) {
    at = next = (at + align - 1) & ~(align - 1);
    if (at > hi - size) return NULL;
    for (int i = 0; i < MAX_BLOCKS; i++)
      if (g_blocks[i].size && at < g_blocks[i].at + g_blocks[i].size && g_blocks[i].at < at + size && g_blocks[i].at + g_blocks[i].size > next)
        next = g_blocks[i].at + g_blocks[i].size;
    if (next == at) {
      g_blocks[slot].at = at;
      g_blocks[slot].size = size;
      uint32_t now = heap_caps_get_free_size(caps), *least = &g_min_free[!!(caps & MALLOC_CAP_SPIRAM)];
      if (now < *least) *least = now;
      return (void *)at;
    }
  }
}
static int heap_caps_monitor_local_minimum_free_size_start(void) {
  static void *mem;
  if (!mem) mem = heap_caps_aligned_alloc(64, 64, MALLOC_CAP_SPIRAM);  /* like the chip */
  for (int i = 0; i < 2; i++) g_min_free[i] = heap_caps_get_free_size(i ? MALLOC_CAP_SPIRAM : MALLOC_CAP_INTERNAL);
  return 0;
}
static void heap_caps_free(void *p) { for (int i = 0; i < MAX_BLOCKS; i++) if (g_blocks[i].size && g_blocks[i].at == (uint32_t)p) g_blocks[i].size = 0; }

static size_t heap_caps_get_allocated_size(void *p) {
  for (int i = 0; i < MAX_BLOCKS; i++) if (g_blocks[i].size && g_blocks[i].at == (uint32_t)p) return g_blocks[i].size;
  return 0;
}
/* esp_memory_utils.h */
static int esp_ptr_external_ram(const void *p) { return (uint32_t)p - PSRAM_BASE < PSRAM_SIZE; }

/* freertos/task.h: the stack is the 32 KB after .bss, see qemu.py */
extern uint8_t _bss_end[], _stack[];
static uint8_t *pxTaskGetStackStart(void *task) { return _bss_end; }
static uint32_t uxTaskGetStackHighWaterMark(void *task) {
  uint32_t n = 0;
  while (_bss_end + n < _stack && ((volatile uint8_t *)_bss_end)[n] == 0xA5) n++;
  return n;
}

/* esp_partition.h, esp_cache.h, soc/ext_mem_defs.h: the flash is a part of the PSRAM. QEMU has that at a second address for instructions, like the chip */
#define SOC_DRAM0_CACHE_ADDRESS_LOW PSRAM_BASE
#define SOC_IRAM0_CACHE_ADDRESS_LOW 0x42000000u
#define FLASH_AT (PSRAM_BASE + PSRAM_SIZE - FLASH_SIZE)
enum { ESP_OK, ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, ESP_PARTITION_MMAP_INST };
enum { ESP_CACHE_MSYNC_FLAG_DIR_M2C, ESP_CACHE_MSYNC_FLAG_TYPE_INST, ESP_CACHE_MSYNC_FLAG_TYPE_DATA, ESP_CACHE_MSYNC_FLAG_DIR_C2M,
       ESP_CACHE_MSYNC_FLAG_INVALIDATE, ESP_CACHE_MSYNC_FLAG_UNALIGNED };
typedef struct { uint32_t size; } esp_partition_t;
typedef int esp_partition_mmap_handle_t;
static const esp_partition_t *esp_partition_find_first(int type, int subtype, const char *name) {
  static const esp_partition_t code = { FLASH_SIZE };
  return &code;
}
static int esp_partition_mmap(const esp_partition_t *p, uint32_t off, uint32_t size, int bus, const void **ptr, esp_partition_mmap_handle_t *map) {
  *ptr = (const void *)(FLASH_AT + off - SOC_DRAM0_CACHE_ADDRESS_LOW + SOC_IRAM0_CACHE_ADDRESS_LOW);
  return ESP_OK;
}
static int esp_partition_erase_range(const esp_partition_t *p, uint32_t off, uint32_t size) {
  for (uint32_t i = 0; i < size; i++) ((volatile uint8_t *)FLASH_AT)[off + i] = 0xFF;
  return ESP_OK;
}
static int esp_partition_write(const esp_partition_t *p, uint32_t off, const void *src, uint32_t size) {  /* flash can only clear bits */
  for (uint32_t i = 0; i < size; i++) ((volatile uint8_t *)FLASH_AT)[off + i] &= ((const uint8_t *)src)[i];
  return ESP_OK;
}
static int esp_cache_msync(void *p, size_t size, int flags) { return ESP_OK; }

/* driver/uart.h: polled. The CPU sleeps for 50 us between polls: QEMU would keep a host CPU busy, and it refills the 128 byte FIFO when a timer fires */
#define TINYGRAD_USE_UART0 1
#define UART_FIFO REG(0x60000000)
#define UART_CLKDIV REG(0x60000014)
#define UART_STATUS REG(0x6000001C)
#define pdMS_TO_TICKS(x) (x)
enum { UART_NUM_0, UART_DATA_8_BITS, UART_STOP_BITS_1, UART_SCLK_DEFAULT };
typedef struct { int baud_rate, data_bits, stop_bits, source_clk; } uart_config_t;
static void uart_driver_install(int port, int rx, int tx, int queue, void *q, int flags) {}
static void uart_param_config(int port, const uart_config_t *cfg) { UART_CLKDIV = 1; }  /* QEMU receives no faster than the baud rate */
static int uart_read_bytes(int port, void *buf, uint32_t n, int ticks) {
  static uint32_t idle;
  static int64_t last;
  uint32_t got = 0, old;
  while (got < n && (UART_STATUS & 0x3FF)) ((uint8_t *)buf)[got++] = UART_FIFO;
  if (got) { idle = 0; last = esp_timer_get_time(); }
  else if (++idle > 10) {
    if (esp_timer_get_time() - last > 3600000000LL) __asm__ volatile("movi a2, 1\n movi a3, 0\n simcall" ::: "a2", "a3");  /* its process was killed */
    /* the interrupt stays masked until waiti: taken before it, nothing would end the sleep. on a busy host the time can be over when
       the timer is set, or just then. It would wait for ccount to wrap around, 107 s: no sleep in that case */
    __asm__ volatile("rsil %0, 15\n wsr.ccompare2 %1\n wsr.intenable %2\n rsync\n rsr.ccount %0\n sub %0, %1, %0\n blti %0, 1, 1f\n waiti 0\n"
                     "1: rsil %0, 0" : "=&r"(old) : "r"(ccount() + 50 * CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ), "r"(1 << 16));
  }
  return got;
}
static int uart_write_bytes(int port, const char *buf, uint32_t n) {
  uint32_t sent = 0;
  while (sent < n && ((UART_STATUS >> 16) & 0x3FF) < 120) UART_FIFO = buf[sent++];
  return sent;
}

/* the chip has its internal RAM at a second address for instructions, but for the last 64 KB. QEMU has another RAM there: what the firmware copies
 * goes to both */
#include <string.h>
#define SOC_DIRAM_DRAM_HIGH 0x3FCF0000u
static void *shim_memcpy(void *to, const void *from, size_t n) {
  uint32_t left = SOC_DIRAM_DRAM_HIGH - (uint32_t)to;
  if ((char *)to >= _heap_start && (uint32_t)to < SOC_DIRAM_DRAM_HIGH) memcpy((char *)to + 0x6F0000, from, n < left ? n : left);
  return memcpy(to, from, n);
}

/* QEMU 9.2.2 reads the word before the one that ee.ldxq.32 is to read, qemu.py corrects that in the kernels */
static int ldxq_reads_the_word_before(void) {
  static const uint32_t words[2] = {1, 2};
  static const uint16_t at = 1;
  uint32_t v[4] __attribute__((aligned(16)));
  __asm__ volatile("ee.vldbc.16 q0,%1\n ee.ldxq.32 q1,q0,%2,0,0\n ee.vst.128.ip q1,%0,0" : : "r"(v), "r"(&at), "r"(words) : "memory");
  return v[0] == 1;
}
/* and ee.vadds and ee.vsubs stop at -127 and -32767 instead of -128 and -32768 */
static int saturates_one_too_high(void) {
  static const int8_t low = -100;
  int8_t v[16] __attribute__((aligned(16)));
  __asm__ volatile("ee.vldbc.8 q0,%1\n ee.vadds.s8 q0,q0,q0\n ee.vst.128.ip q0,%0,0" : : "r"(v), "r"(&low) : "memory");
  return v[0] == -127;
}
/* and a negative sum that wur writes to ACCX is a positive one for ee.vmulas: -2 + 0 gives the highest value */
static int accx_loses_its_sign(void) {
  static const int8_t zeros[16] __attribute__((aligned(16)));
  uint32_t low;
  __asm__ volatile("ee.zero.accx\n wur.accx_0 %1\n wur.accx_1 %1\n ee.vld.128.ip q0,%2,0\n ee.vmulas.s8.accx q0,q0\n rur.accx_0 %0"
                   : "=&r"(low) : "r"(-2), "r"(zeros) : "memory");
  return low != -2u;
}

#define TINYGRAD_NO_SMP 1
#define memcpy shim_memcpy
#include "tinygrad_rpc.c"

__attribute__((used)) static void shim_main(void) {
  extern uint8_t _bss_start[];
  for (uint8_t *p = _bss_start; p < _bss_end; p++) *(volatile uint8_t *)p = 0;
  for (uint8_t *p = _bss_end; p < (uint8_t *)__builtin_frame_address(0) - 128; p++) *(volatile uint8_t *)p = 0xA5;  /* as FreeRTOS does */
  for (uint32_t i = 0; i < PSRAM_SIZE >> 16; i++) REG(0x600C5000 + 4 * i) = 1 << 15 | i;  /* MMU: 64 KB pages of PSRAM */
  if (!ldxq_reads_the_word_before() || !saturates_one_too_high() || !accx_loses_its_sign())
    __asm__ volatile("movi a2, 1\n movi a3, 84\n simcall" ::: "a2", "a3");
  app_main();
}
