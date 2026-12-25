#ifndef GUFO_TENSOR_CODEC_H_
#define GUFO_TENSOR_CODEC_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust tensor codecs: matrices of weights to and from
   the bytes of a tensor format. src/runtime/quant/ registers the formats. */
typedef enum GufoTensorCodecStatus {
  GUFO_TENSOR_CODEC_OK = 0,
  /* The format does not hold a matrix of this shape. */
  GUFO_TENSOR_CODEC_SHAPE = 1,
  /* Decoding: bytes no encoder writes. Encoding: an input is not finite, not
     in its range or too large. */
  GUFO_TENSOR_CODEC_VALUES = 2,
  GUFO_TENSOR_CODEC_MEMORY = 3,
  /* A caller bug (null pointer) or a codec bug. */
  GUFO_TENSOR_CODEC_INTERNAL = 4,
} GufoTensorCodecStatus;

/* A matrix of `rows` rows of `cols` weights, both multiples of 128, in a Goat
   format with `group` weights per gain and offset: 128, 64 or 32. */
typedef struct GufoGoatShape {
  size_t group;
  size_t rows;
  size_t cols;
} GufoGoatShape;

/* Encoded bytes of the matrix, or 0 when the format does not hold it. */
size_t gufo_goat_bytes(GufoGoatShape shape);

/* Decodes the gufo_goat_bytes(shape) bytes at data and undoes the rotation.
   input_signs holds cols and output_signs rows little-endian f16 factors, at
   any alignment; out takes rows * cols weights (initialized). */
GufoTensorCodecStatus gufo_goat_decode(GufoGoatShape shape, const uint8_t* data,
                                       const uint8_t* input_signs,
                                       const uint8_t* output_signs, float* out);

/* Encodes the rows * cols rotated weights, which it overwrites, into the
   gufo_goat_bytes(shape) bytes at out (initialized). upper is the cols * cols
   upper triangular factor U of the inverse of the inputs' second moments H in
   the rotated basis (inv(H) = transpose(U) * U), and importance the diagonal
   of H. */
GufoTensorCodecStatus gufo_goat_encode(GufoGoatShape shape, float* weights,
                                       const float* upper,
                                       const float* importance, uint8_t* out);

/* An EXL3 matrix of `rows` outputs by `cols` inputs, both multiples of 128, in
   3 to 5 bits per weight. */
typedef struct GufoExl3Shape {
  size_t bits;
  size_t rows;
  size_t cols;
} GufoExl3Shape;

/* Decodes the rows * cols / 8 * bits bytes at data like gufo_goat_decode. */
GufoTensorCodecStatus gufo_exl3_decode(GufoExl3Shape shape, const uint8_t* data,
                                       const uint8_t* input_signs,
                                       const uint8_t* output_signs, float* out);

/* Decodes blocks of 36 bytes to 64 weights each (out: initialized). */
GufoTensorCodecStatus gufo_nvfp4_decode(const uint8_t* data, size_t blocks,
                                        float* out);

/* Decodes blocks of 210 bytes to 256 weights each (out: initialized). */
GufoTensorCodecStatus gufo_q6_k_decode(const uint8_t* data, size_t blocks,
                                       float* out);

#ifdef __cplusplus
}
#endif

#endif
