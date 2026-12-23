# The tinygrad RPC server plus commands (0x50+) that run a model with ESP-DL, in one firmware.
# WHOLE_ARCHIVE: espdl_commands.cpp only overrides weak symbols, so nothing else would pull it out of the archive.
idf_component_register(
    SRCS "../../../rpc_firmware/main/tinygrad_rpc.c" "espdl_commands.cpp"
    INCLUDE_DIRS "."
    REQUIRES driver esp_app_format esp_timer esp_mm esp_rom esp_system esp_partition
    WHOLE_ARCHIVE
)
