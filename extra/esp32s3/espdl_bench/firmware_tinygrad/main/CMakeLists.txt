idf_component_register(
    SRCS "../../../rpc_firmware/main/tinygrad_rpc.c" "tinygrad_commands.c"
    INCLUDE_DIRS "."
    REQUIRES driver esp_timer esp_mm esp_rom esp_psram model
    WHOLE_ARCHIVE
)
