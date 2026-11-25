# XRT cmake package on some systems references missing static libs; avoid it and link directly.
find_library(XRT_COREUTIL_LIBRARY NAMES xrt_coreutil REQUIRED)
find_path(XRT_INCLUDE_DIR NAMES xrt/xrt_device.h REQUIRED)

message(STATUS "Found XRT coreutil: ${XRT_COREUTIL_LIBRARY}")
message(STATUS "Found XRT headers: ${XRT_INCLUDE_DIR}")

file(GLOB GGML_HEADERS_XDNA "*.h" "*.hpp")
file(GLOB GGML_SOURCES_XDNA "*.cpp")

ggml_add_backend_library(ggml-xdna
    ${GGML_SOURCES_XDNA}
    ${GGML_HEADERS_XDNA}
)

target_include_directories(ggml-xdna PRIVATE ${XRT_INCLUDE_DIR})
target_link_libraries(ggml-xdna PRIVATE ${XRT_COREUTIL_LIBRARY})

if (CMAKE_SYSTEM_NAME MATCHES "Linux")
    target_link_libraries(ggml-xdna PRIVATE dl)
endif()

if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(ggml-xdna PRIVATE -mavx2 -mfma)
endif()
