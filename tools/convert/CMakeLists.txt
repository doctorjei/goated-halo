# gguf_encode, the worker of tools/convert/convert.py (see README.md). Each
# name in GUFO_CONVERT_FORMATS adds encode_<name>.cpp, which registers its
# format with the worker.
set(GUFO_CONVERT_FORMATS f32 fp8g i4r128 q6_k q8_0)

add_executable(gguf_encode EXCLUDE_FROM_ALL encode_main.cpp source.cpp)
foreach (format IN LISTS GUFO_CONVERT_FORMATS)
  target_sources(gguf_encode PRIVATE encode_${format}.cpp)
endforeach()
target_link_libraries(gguf_encode PRIVATE gufo_core)
