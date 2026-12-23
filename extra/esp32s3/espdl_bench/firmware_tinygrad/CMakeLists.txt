# Runs one model that export_esp32s3.py wrote: MODEL_DIR is its component (bench.py adds model_tensors.h), WEIGHTS is flash or psram
cmake_minimum_required(VERSION 3.16)
set(SDKCONFIG_DEFAULTS "../../rpc_firmware/sdkconfig.defaults;../sdkconfig.board;sdkconfig.defaults")
if("$ENV{WEIGHTS}" STREQUAL "psram")
  list(APPEND SDKCONFIG_DEFAULTS "sdkconfig.weights_in_psram")
endif()
set(EXTRA_COMPONENT_DIRS "$ENV{MODEL_DIR}")
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(firmware_tinygrad)
# weights that are used in PSRAM are not in the image: bench.py takes them out of model.c.obj and sends them, that is much faster than flash
if("$ENV{WEIGHTS}" STREQUAL "psram")
  idf_component_get_property(model model COMPONENT_LIB)
  target_compile_definitions(${model} PRIVATE "MODEL_WEIGHT_ATTR=__attribute__((section(\".ext_ram_noinit\")))")
endif()
