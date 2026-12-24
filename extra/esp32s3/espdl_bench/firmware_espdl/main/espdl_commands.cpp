/* ESP-DL commands (0x50+) for the tinygrad ESP32-S3 RPC firmware. The .espdl file is in the "model" flash partition. */
#include <cstdio>
#include <cstring>
#include "dl_model_base.hpp"
#include "dl_module_creator.hpp"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_private/startup_internal.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"

enum { CMD_LOAD = 0x50, CMD_RUN, CMD_SET, CMD_GET, CMD_FLASH_CRC, CMD_FLASH_WRITE };

// ESP-DL has a global constructor that computes a float table, before FreeRTOS turns the FPU on for a task
ESP_SYSTEM_INIT_FN(espdl_bench_fpu, CORE, BIT(0), 999) {
  __asm__ volatile("wsr %0, cpenable\n\trsync" :: "r"(0xff));
  return ESP_OK;
}

/* DOANet is newer than ESP-DL 3.3.17, whose StreamingCache mixes up the frames when an axis in front of the frame axis is larger than 1.
 * This is what ESP-DL does since then, it can go with the next release. */
class StreamingCache : public dl::module::Module {
  int m_history, m_axis;
  uint8_t *m_cache = nullptr;
  size_t m_cache_bytes = 0;

public:
  StreamingCache(const char *name, int window_size, int frame_axis, dl::quant_type_t quant_type)
      : Module(name, dl::MODULE_NON_INPLACE, quant_type), m_history(window_size - 1), m_axis(frame_axis) {}
  ~StreamingCache() { heap_caps_free(m_cache); }

  std::vector<std::vector<int>> get_output_shape(std::vector<std::vector<int>> &input_shapes) override {
    std::vector<int> shape = input_shapes[0];
    shape[m_axis] += m_history;
    return {shape};
  }
  void forward(dl::ModelContext *context, dl::runtime_mode_t mode) override {
    dl::TensorBase *in = context->get_tensor(m_inputs_index[0]), *out = context->get_tensor(m_outputs_index[0]);
    size_t frame = in->axis_offset[m_axis] * in->get_dtype_bytes(), history = m_history * frame, now = in->get_shape()[m_axis] * frame;
    size_t rows = in->get_bytes() / now;
    if (!m_cache) {
      m_cache_bytes = rows * history;
      m_cache = (uint8_t *)heap_caps_aligned_calloc(16, 1, m_cache_bytes, MALLOC_CAP_DEFAULT);
    }
    uint8_t *x = (uint8_t *)in->get_element_ptr(), *y = (uint8_t *)out->get_element_ptr(), *c = m_cache;
    for (size_t i = 0; i < rows; i++, x += now, y += history + now, c += history) {
      dl::tool::copy_memory(y, c, history);
      dl::tool::copy_memory(y + history, x, now);
      dl::tool::copy_memory(c, y + now, history);
    }
  }
  void reset() override { if (m_cache) memset(m_cache, 0, m_cache_bytes); }
  static Module *deserialize(fbs::FbsModel *model, std::string name) {
    int window_size = 1, frame_axis = 1;
    dl::quant_type_t quant_type;
    model->get_operation_attribute(name, "window_size", window_size);
    model->get_operation_attribute(name, "frame_axis", frame_axis);
    model->get_operation_attribute(name, "quant_type", quant_type);
    return new StreamingCache(name.c_str(), window_size, frame_axis, quant_type);
  }
};

static dl::Model *g_model = nullptr;
static const void *g_file = nullptr;
static esp_partition_mmap_handle_t g_map;

static int fail(uint8_t *resp, uint32_t cap, uint32_t *rlen, const char *msg) {
  int n = snprintf((char *)resp, cap, "%s", msg);
  *rlen = n < 0 ? 0 : (uint32_t)n;
  return 1;
}

extern "C" void tinygrad_rpc_ext_reset(void) {
  delete g_model;
  g_model = nullptr;
  if (g_file) esp_partition_munmap(g_map);
  g_file = nullptr;
  static void *guard = nullptr;
  if (!guard) {  // ESP-DL's kernels read beyond the end of a buffer, and nothing is mapped after the PSRAM: keep its last 4 KB out of use.
                 // Here and not in CMD_LOAD: for a moment nothing is free, that is not what the first model takes
    void *low = heap_caps_malloc(heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM) - 4096, MALLOC_CAP_SPIRAM);
    guard = heap_caps_malloc(heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM), MALLOC_CAP_SPIRAM);
    heap_caps_free(low);
  }
}

extern "C" int tinygrad_rpc_ext(uint8_t cmd, const uint8_t *p, uint32_t len, uint8_t *resp, uint32_t cap, uint32_t *rlen) {
  if (cmd < CMD_LOAD || cmd > CMD_FLASH_WRITE) return -1;
  uint32_t u[3] = {0};
  memcpy(u, p, len < sizeof(u) ? len : sizeof(u));
  const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "model");
  if (!part) return fail(resp, cap, rlen, "no model partition");

  if (cmd == CMD_FLASH_CRC) {  // bytes -> their crc: is this file there already?
    uint32_t crc = 0;
    if (u[0] > part->size) return fail(resp, cap, rlen, "the file is larger than the partition");
    for (uint32_t o = 0, n; o < u[0]; o += n) {
      n = u[0] - o < 4096 ? u[0] - o : 4096;
      if (esp_partition_read(part, o, resp, n) != ESP_OK) return fail(resp, cap, rlen, "flash read");
      crc = esp_rom_crc32_le(crc, resp, n);
    }
    memcpy(resp, &crc, 4);
    *rlen = 4;
    return 0;
  }
  if (cmd == CMD_FLASH_WRITE) {  // offset, data: one sector
    if (u[0] % 4096 || len < 4) return fail(resp, cap, rlen, "not at a sector");
    if (esp_partition_erase_range(part, u[0], 4096) != ESP_OK) return fail(resp, cap, rlen, "flash erase");
    if (esp_partition_write(part, u[0], p + 4, len - 4) != ESP_OK) return fail(resp, cap, rlen, "flash write");
    return 0;
  }
  if (cmd == CMD_LOAD) {  // file size, bytes of internal RAM for the intermediates, copy the weights to PSRAM -> PSRAM in use
    tinygrad_rpc_ext_reset();
    if (esp_partition_mmap(part, 0, u[0], ESP_PARTITION_MMAP_DATA, &g_file, &g_map) != ESP_OK) return fail(resp, cap, rlen, "flash mmap");
    dl::module::ModuleCreator::get_instance()->register_dl_modules();
    dl::module::ModuleCreator::get_instance()->register_module("StreamingCache", StreamingCache::deserialize);
    uint32_t before = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    g_model = new dl::Model((const char *)g_file, fbs::MODEL_LOCATION_IN_FLASH_RODATA, (int)u[1], dl::MEMORY_MANAGER_GREEDY, nullptr, u[2] != 0);
    if (!g_model->is_built()) {
      tinygrad_rpc_ext_reset();
      return fail(resp, cap, rlen, "the model does not fit");
    }
    uint32_t used = before - heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    memcpy(resp, &used, 4);
    *rlen = 4;
    return 0;
  }
  if (!g_model) return fail(resp, cap, rlen, "no model");
  if (cmd == CMD_RUN) {  // cores -> microseconds. The planner reuses the memory of the inputs: they have to be set again before each run
    int64_t t0 = esp_timer_get_time();
    g_model->run(u[0] == 2 ? dl::RUNTIME_MODE_MULTI_CORE : dl::RUNTIME_MODE_SINGLE_CORE);
    uint32_t us = (uint32_t)(esp_timer_get_time() - t0);
    memcpy(resp, &us, 4);
    *rlen = 4;
    return 0;
  }
  // CMD_SET: input, offset, data. CMD_GET: output, offset, size. They are numbered in the order of their names
  uint32_t i = 0;
  for (auto &kv : cmd == CMD_SET ? g_model->get_inputs() : g_model->get_outputs()) {
    if (i++ != u[0]) continue;
    uint32_t n = cmd == CMD_SET ? len - 8 : u[2], size = (uint32_t)kv.second->get_bytes();
    if (n > cap || u[1] > size || n > size - u[1]) break;
    uint8_t *data = (uint8_t *)kv.second->get_element_ptr() + u[1];
    if (cmd == CMD_SET) memcpy(data, p + 8, n);
    else memcpy(resp, data, *rlen = n);
    return 0;
  }
  return fail(resp, cap, rlen, "no such tensor");
}
