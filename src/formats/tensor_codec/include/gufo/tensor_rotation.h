#ifndef GUFO_TENSOR_ROTATION_H_
#define GUFO_TENSOR_ROTATION_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust reader of `rotation.*` metadata, which says how
   a file's tensors are rotated. src/runtime/quant/rotation_metadata.hpp
   describes the keys and wraps this for C++. */

/* A byte range; data may be null only when len is 0. */
typedef struct GufoRotationText {
  const uint8_t* data;
  size_t len;
} GufoRotationText;

typedef enum GufoRotationKind {
  /* A type no rotation key has. */
  GUFO_ROTATION_KIND_OTHER = 0,
  GUFO_ROTATION_KIND_UNSIGNED = 1,
  GUFO_ROTATION_KIND_TEXTS = 2,
  GUFO_ROTATION_KIND_UNSIGNEDS = 3,
  GUFO_ROTATION_KIND_SIGNEDS = 4,
} GufoRotationKind;

/* The value of a metadata key: `kind` says which field it is in, and `len` is
   the length of an array. */
typedef struct GufoRotationValue {
  GufoRotationKind kind;
  uint64_t number;
  const GufoRotationText* texts;
  const uint64_t* unsigneds;
  const int64_t* signeds;
  size_t len;
} GufoRotationValue;

/* A tensor of the file: its GGML type, its dimensions, the row length first,
   and its bytes. */
typedef struct GufoRotationTensor {
  uint32_t ggml_type;
  const uint64_t* dimensions;
  size_t dimension_count;
  GufoRotationText bytes;
} GufoRotationTensor;

/* A tensor rotated along its rows in blocks of input_block, a power of two,
   and across them in blocks of output_block, with the signs in the two named
   tensors. */
typedef struct GufoRotationRecord {
  GufoRotationText tensor;
  uint32_t input_block;
  uint32_t output_block;
  GufoRotationText input_signs;
  GufoRotationText output_signs;
} GufoRotationRecord;

/* Fill *value or *tensor and return 1, or return 0 when the file has none of
   that name. What they point to must stay valid until the call returns. */
typedef int (*GufoRotationFindValueFn)(void* context, GufoRotationText key,
                                       GufoRotationValue* value);
typedef int (*GufoRotationFindTensorFn)(void* context, GufoRotationText name,
                                        GufoRotationTensor* tensor);
/* Each takes ranges valid for its call. */
typedef void (*GufoRotationRecordFn)(void* context,
                                     const GufoRotationRecord* record);
typedef void (*GufoRotationErrorFn)(void* context, GufoRotationText message);

typedef struct GufoRotationFile {
  void* context;
  GufoRotationFindValueFn find_value;
  GufoRotationFindTensorFn find_tensor;
} GufoRotationFile;

typedef enum GufoRotationStatus {
  /* `record` got every record, none for a file without rotation.* keys. */
  GUFO_ROTATION_OK = 0,
  /* `error` got what is malformed, unknown or not supported yet. */
  GUFO_ROTATION_REFUSED = 1,
  /* A caller bug (null pointer) or a reader bug. */
  GUFO_ROTATION_INTERNAL = 2,
} GufoRotationStatus;

/* Checks every record against the file's tensors, sign values included. The
   callbacks get file.context. */
GufoRotationStatus gufo_rotation_read(GufoRotationFile file,
                                      GufoRotationRecordFn record,
                                      GufoRotationErrorFn error);

#ifdef __cplusplus
}
#endif

#endif
