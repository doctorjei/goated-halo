gufo_add_test(ggml_dequant_test
  SOURCES ggml_dequant_test.cpp
  LIBS gufo_core
  LABELS cpu core quant)

gufo_add_test(ggml_gemm_parity_test
  SOURCES ggml_gemm_parity_test.cpp
  LIBS gufo_core
  LABELS cpu core quant)

gufo_add_test(goat_format_test
  SOURCES goat_format_test.cpp
  LIBS gufo_core
  LABELS cpu core quant)

gufo_add_test(i4r_rotation_test
  SOURCES i4r_rotation_test.cpp
  LIBS gufo_core
  LABELS cpu core quant)

gufo_add_test(ht4_store_test
  SOURCES ht4_store_test.cpp
  LIBS gufo_core
  LABELS cpu core quant)

gufo_add_test(exl3_format_test
  SOURCES exl3_format_test.cpp
  LIBS gufo_core
  LABELS cpu core quant)

gufo_add_test(k_quant_formats_test
  SOURCES k_quant_formats_test.cpp
  LIBS gufo_core
  LABELS cpu core quant)

gufo_add_test(nvfp4_format_test
  SOURCES nvfp4_format_test.cpp
  LIBS gufo_core
  LABELS cpu core quant)

gufo_add_test(rotation_metadata_test
  SOURCES rotation_metadata_test.cpp
  LIBS gufo_core
  LABELS cpu core quant)

gufo_add_test(tensor_format_test
  SOURCES tensor_format_test.cpp
  LIBS gufo_core
  LABELS cpu core quant)
