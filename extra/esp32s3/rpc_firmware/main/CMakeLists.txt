idf_component_register(
    SRCS "tinygrad_rpc.c"
    INCLUDE_DIRS "."
    REQUIRES driver esp_timer esp_mm esp_partition esp_rom
)
