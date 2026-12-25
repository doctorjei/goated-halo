#ifndef GUFO_TENSOR_CODEC_H_
#define GUFO_TENSOR_CODEC_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust tensor decoders: from the bytes of a tensor
   format to the values they stand for. */
typedef enum GufoTensorCodecStatus {
  GUFO_TENSOR_CODEC_OK = 0,
  /* A buffer has another size than its blocks need. */
  GUFO_TENSOR_CODEC_SHAPE = 1,
  /* A caller bug (null pointer) or a decoder bug. */
  GUFO_TENSOR_CODEC_INTERNAL = 2,
} GufoTensorCodecStatus;

/* Decodes blocks of 210 bytes to 256 weights each (out: initialized). */
GufoTensorCodecStatus gufo_q6_k_decode(const uint8_t* data, size_t blocks,
                                       float* out);

#ifdef __cplusplus
}
#endif

#endif
