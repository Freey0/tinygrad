# internally_implemented.cpp and its headers are the official files, they have to stay as they are
set(OFFICIAL "${CMAKE_BINARY_DIR}/../../tiny")
idf_component_register(
    SRCS "submitter_implemented.cpp" "${OFFICIAL}/api/internally_implemented.cpp"
    INCLUDE_DIRS "${OFFICIAL}"
    REQUIRES driver esp_timer model
    LDFRAGMENTS linker.lf
)
