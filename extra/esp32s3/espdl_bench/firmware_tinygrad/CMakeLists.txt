# Runs one model that export_esp32s3.py wrote: MODEL_DIR is its component (bench.py adds model_tensors.h), WEIGHTS is flash or psram
cmake_minimum_required(VERSION 3.16)
set(SDKCONFIG_DEFAULTS "../../rpc_firmware/sdkconfig.defaults;../sdkconfig.board;sdkconfig.defaults")
if("$ENV{WEIGHTS}" STREQUAL "psram")
  list(APPEND SDKCONFIG_DEFAULTS "sdkconfig.weights_in_psram")
endif()
set(EXTRA_COMPONENT_DIRS "$ENV{MODEL_DIR}")
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(firmware_tinygrad)
