cmake_minimum_required(VERSION 3.16)
set(SDKCONFIG_DEFAULTS "../rpc_firmware/sdkconfig.defaults;sdkconfig.defaults")
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(tinygrad_esp32s3_espnn_bench)
