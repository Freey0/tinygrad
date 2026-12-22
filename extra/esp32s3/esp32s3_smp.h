#ifndef TINYGRAD_ESP32S3_SMP_H
#define TINYGRAD_ESP32S3_SMP_H
#include <stdint.h>
#if defined(ESP_PLATFORM) && !defined(TINYGRAD_NO_SMP) && !defined(CONFIG_FREERTOS_UNICORE)
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#define TINYGRAD_HAS_SMP 1
static volatile struct { void (*fn)(const uintptr_t *, int); const uintptr_t *args; } _tg_job;
static StackType_t _tg_c1_stack[8192] __attribute__((aligned(16)));
static StaticTask_t _tg_c1_tcb;
static TaskHandle_t _tg_c1_task;
static StaticSemaphore_t _tg_done_buf;
static SemaphoreHandle_t _tg_done;
static void _tg_c1(void *p) {
  (void)p;
  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    __asm__ volatile("isync" ::: "memory");
    void (*fn)(const uintptr_t *, int) = _tg_job.fn;
    const uintptr_t *args = _tg_job.args;
    fn(args, 1);
    xSemaphoreGive(_tg_done);
  }
}
static inline void _tg_run2(void (*fn)(const uintptr_t *, int), const uintptr_t *args) {
  if (!_tg_c1_task) {
    if (!_tg_done) _tg_done = xSemaphoreCreateBinaryStatic(&_tg_done_buf);
    _tg_c1_task = xTaskCreateStaticPinnedToCore(_tg_c1, "tg1", sizeof(_tg_c1_stack) / sizeof(StackType_t),
                                                NULL, uxTaskPriorityGet(NULL), _tg_c1_stack, &_tg_c1_tcb, 1 - xPortGetCoreID());
  }
  if (!_tg_c1_task || !_tg_done) { fn(args, 0); fn(args, 1); return; }
  _tg_job.fn = fn; _tg_job.args = args;
  __asm__ volatile("memw" ::: "memory");
  xTaskNotifyGive(_tg_c1_task);
  fn(args, 0);
  xSemaphoreTake(_tg_done, portMAX_DELAY);
}
#else
static inline void _tg_run2(void (*fn)(const uintptr_t *, int), const uintptr_t *args) { fn(args, 0); fn(args, 1); }
#endif
#endif
