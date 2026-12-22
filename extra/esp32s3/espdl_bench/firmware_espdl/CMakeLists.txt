cmake_minimum_required(VERSION 3.16)
set(SDKCONFIG_DEFAULTS "../../rpc_firmware/sdkconfig.defaults;../sdkconfig.board")
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(firmware_espdl)
