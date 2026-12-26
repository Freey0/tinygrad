/* What MLPerf Tiny wants from a chip (api/submitter_implemented.h): the port, the clock, and a model of export_esp32s3.py. The rest of the test is
 * the official internally_implemented.cpp. The mode for energy is not here, it needs a pin and a power monitor */
#include <assert.h>
#include <math.h>
#include "api/internally_implemented.h"
#include "api/submitter_implemented.h"
#include "driver/uart.h"
#include "driver/usb_serial_jtag.h"
#include "esp_attr.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "hal/usb_serial_jtag_ll.h"
extern "C" {
#include "model.h"
}
/* mlperf_tiny.py defines TH_MODEL_VERSION, RAW_T, ZERO, STEP, OUTPUT_T, and OUTPUT_SCALE if there are no classes */
static const int INPUTS = MODEL_INPUT0_NUMEL, OUTPUTS = MODEL_OUTPUT0_NUMEL;

EXT_RAM_BSS_ATTR static RAW_T raw[INPUTS]; /* the values of a test file */
static int8_t *input; /* from the heap: it has internal memory that no static variable can have, and vww needs all that they can have */
alignas(16) static OUTPUT_T output[OUTPUTS];

void th_load_tensor() {
  ee_get_buffer((uint8_t *)raw, sizeof(raw));
  for (int i = 0; i < INPUTS; i++) input[i] = (int8_t)fmaxf(-128, fminf(127, floorf((raw[i] - ZERO) / STEP + 0.5f)));
}

void th_infer() { model_forward(input, output); }

void th_results() {
  th_printf("m-results-[");
#ifdef OUTPUT_SCALE /* the model draws its input again: how far it is off says how unusual the sound is */
  float sum = 0;
  for (int i = 0; i < OUTPUTS; i++) sum += (output[i] * OUTPUT_SCALE - raw[i]) * (output[i] * OUTPUT_SCALE - raw[i]);
  th_printf("%0.3f", sum / OUTPUTS);
#else
  for (int i = 0; i < OUTPUTS; i++) th_printf(i ? ",%0.3f" : "%0.3f", output[i]);
#endif
  th_printf("]\r\n");
}

void th_timestamp() { th_printf("m-lap-us-%llu\r\n", esp_timer_get_time()); } /* EE_MSG_TIMESTAMP starts from 0 again after 71 minutes */
void th_timestamp_initialize() {
  th_printf(EE_MSG_TIMESTAMP_MODE);
  th_timestamp();
}

/* USB if a computer is there: it says every ms that a frame starts. Else the UART: a board with a bridge, and QEMU. ESP-IDF has
 * usb_serial_jtag_is_connected() for this, but that waits for a clock that QEMU does not have */
static bool usb, asked;
void th_serialport_initialize() {
  for (int i = 0; i < 100 && !usb; i++) { /* 1 s: after power-on the computer needs some time */
    vTaskDelay(pdMS_TO_TICKS(10));
    usb = usb_serial_jtag_ll_get_intraw_mask() & USB_SERIAL_JTAG_INTR_SOF;
  }
  usb_serial_jtag_driver_config_t cfg = {.tx_buffer_size = 4096, .rx_buffer_size = 4096};
  if (usb) usb_serial_jtag_driver_install(&cfg);
  else uart_driver_install(UART_NUM_0, 4096, 4096, 0, NULL, 0);
}
void th_printf(const char *fmt, ...) {
  if (!asked) return; /* USB keeps what is said at the start until the runner is there, and that would take it for the answer to its first command */
  char text[128];
  va_list args;
  va_start(args, fmt);
  int n = vsnprintf(text, sizeof(text), fmt, args);
  va_end(args);
  if (n >= (int)sizeof(text)) n = sizeof(text) - 1;
  if (usb) usb_serial_jtag_write_bytes(text, n, portMAX_DELAY);
  else uart_write_bytes(UART_NUM_0, text, n);
}
char th_getchar() {
  static char buf[64]; /* what USB has, up to one packet: a call for each character made a command take 0.51 ms, not 0.30 ms */
  static int at, n;
  for (; at >= n; at = 0) n = usb ? usb_serial_jtag_read_bytes(buf, sizeof(buf), portMAX_DELAY) : uart_read_bytes(UART_NUM_0, buf, 1, portMAX_DELAY);
  asked = true;
  return buf[at++];
}

void th_command_ready(char volatile *command) { ee_serial_command_parser_callback((char *)command); }
size_t th_strnlen(const char *str, size_t maxlen) { return strnlen(str, maxlen); }
void th_final_initialize() {
  input = (int8_t *)heap_caps_aligned_alloc(16, INPUTS, MALLOC_CAP_INTERNAL);
  assert(input);
}
void th_pre() {}
void th_post() {}

extern "C" void app_main() { /* the same as in the official main.cpp */
  ee_benchmark_initialize();
  for (;;) ee_serial_callback(th_getchar());
}
