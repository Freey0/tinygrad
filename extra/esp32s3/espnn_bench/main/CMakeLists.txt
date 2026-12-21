# The tinygrad RPC server plus esp-nn benchmark commands (0x40+), in one firmware.
# WHOLE_ARCHIVE: espnn_ext.c only overrides a weak symbol, so nothing else would pull it out of the archive.
idf_component_register(
    SRCS "../../rpc_firmware/main/tinygrad_rpc.c" "espnn_ext.c"
    INCLUDE_DIRS "."
    REQUIRES driver esp_timer esp_mm esp_rom esp_hw_support
    WHOLE_ARCHIVE
)
