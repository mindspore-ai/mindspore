/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "nnacl/fp32/strided_slice_fp32.h"
#include <stddef.h>
#include "nnacl/nnacl_common.h"
#include "nnacl/errorcode.h"

int PadStridedSliceParameterTo8D(StridedSliceStruct *strided_slice) {
  if (strided_slice->in_shape_size_ > DIMENSION_8D) {
    return NNACL_STRIDED_SLICE_UNSUPPORTED_MAX_8D;
  }

  int32_t begins[DIMENSION_8D];
  int32_t ends[DIMENSION_8D];
  int32_t strides[DIMENSION_8D];
  int32_t input_shape[DIMENSION_8D];
  int32_t i;
  for (i = 0; i < strided_slice->in_shape_size_; ++i) {
    begins[i] = strided_slice->begins_[i];
    ends[i] = MSMIN(strided_slice->ends_[i], strided_slice->in_shape_[i]);
    strides[i] = strided_slice->strides_[i];
    input_shape[i] = strided_slice->in_shape_[i];
  }

  int32_t real_index = strided_slice->in_shape_size_ - 1;
  for (i = DIMENSION_8D - 1; i >= 0; --i) {
    if (real_index >= 0) {
      strided_slice->begins_[i] = begins[real_index];
      strided_slice->ends_[i] = ends[real_index];
      strided_slice->strides_[i] = strides[real_index];
      strided_slice->in_shape_[i] = input_shape[real_index--];
    } else {
      strided_slice->begins_[i] = 0;
      strided_slice->ends_[i] = 1;
      strided_slice->strides_[i] = 1;
      strided_slice->in_shape_[i] = 1;
    }
  }
  strided_slice->in_shape_size_ = DIMENSION_8D;
  return NNACL_OK;
}

bool LoopContinue(int stride, int i, int end) { return stride > 0 ? i < end : i > end; }

static bool LoopContinueInt64(int stride, int64_t i, int end) { return stride > 0 ? i < end : i > end; }

static bool ComputeSliceOffsets(const StridedSliceStruct *slice, size_t data_type_size, int64_t *dim_offset) {
  int64_t total_in_elems = 1;
  for (int i = DIMENSION_8D - 1; i >= 0; --i) {
    // Each non-empty axis is monotonic. Check the last visited index, not the exclusive end.
    int64_t begin = slice->begins_[i];
    int64_t stride = slice->strides_[i];
    int64_t limit = (int64_t)slice->ends_[i] - (stride > 0 ? 1 : -1);
    int64_t last = begin + (limit - begin) / stride * stride;
    int dim = slice->in_shape_[i];
    if (begin < 0 || begin >= dim || last < 0 || last >= dim) {
      return false;
    }
    if (total_in_elems > INT64_MAX / dim) {
      return false;
    }
    total_in_elems *= dim;
    if (i > 0) {
      dim_offset[i - 1] = total_in_elems;
    }
  }
  return (uint64_t)total_in_elems <= SIZE_MAX / data_type_size;
}

int DoStridedSliceIn8D(const void *input, void *output, StridedSliceStruct *strided_slice) {
  if (strided_slice == NULL) {
    return NNACL_NULL_PTR;
  }
  size_t data_type_size = DataTypeCSize(strided_slice->data_type_);
  if (data_type_size == 0) {
    return NNACL_STRIDED_SLICE_UNSUPPORTED_DATA_TYPE;
  }
  const int *begins = strided_slice->begins_;
  const int *ends = strided_slice->ends_;
  const int *strides = strided_slice->strides_;
  const int *in_shape = strided_slice->in_shape_;
  bool empty = false;
  for (int i = 0; i < DIMENSION_8D; ++i) {
    if (in_shape[i] < 0 || strides[i] == 0) {
      return NNACL_ERR;
    }
    empty = empty || !LoopContinueInt64(strides[i], begins[i], ends[i]);
  }
  if (empty) {
    return NNACL_OK;
  }

  int64_t dim_offset[DIMENSION_8D - 1];
  if (!ComputeSliceOffsets(strided_slice, data_type_size, dim_offset)) {
    return NNACL_ERR;
  }
  if (input == NULL || output == NULL) {
    return NNACL_NULL_PTR;
  }

  const uint8_t *in = (const uint8_t *)input;
  uint8_t *out = (uint8_t *)output;
  size_t out_offset = 0;
  int64_t dim0, dim1, dim2, dim3, dim4, dim5, dim6, dim7;
  for (dim0 = begins[0]; LoopContinueInt64(strides[0], dim0, ends[0]); dim0 += strides[0]) {
    for (dim1 = begins[1]; LoopContinueInt64(strides[1], dim1, ends[1]); dim1 += strides[1]) {
      for (dim2 = begins[2]; LoopContinueInt64(strides[2], dim2, ends[2]); dim2 += strides[2]) {
        for (dim3 = begins[3]; LoopContinueInt64(strides[3], dim3, ends[3]); dim3 += strides[3]) {
          for (dim4 = begins[4]; LoopContinueInt64(strides[4], dim4, ends[4]); dim4 += strides[4]) {
            for (dim5 = begins[5]; LoopContinueInt64(strides[5], dim5, ends[5]); dim5 += strides[5]) {
              for (dim6 = begins[6]; LoopContinueInt64(strides[6], dim6, ends[6]); dim6 += strides[6]) {
                for (dim7 = begins[7]; LoopContinueInt64(strides[7], dim7, ends[7]); dim7 += strides[7]) {
                  int64_t in_offset = dim0 * dim_offset[0] + dim1 * dim_offset[1] + dim2 * dim_offset[2] +
                                      dim3 * dim_offset[3] + dim4 * dim_offset[4] + dim5 * dim_offset[5] +
                                      dim6 * dim_offset[6] + dim7;
                  memcpy(out + out_offset * data_type_size, in + (size_t)in_offset * data_type_size, data_type_size);
                  out_offset++;
                }
              }
            }
          }
        }
      }
    }
  }
  return NNACL_OK;
}

void FastStride(const uint8_t *input, uint8_t *output, int split_len, int stride, size_t outer, size_t inner_size,
                size_t in_offset) {
  if (split_len <= 0 || outer == 0 || inner_size == 0) {
    return;
  }
  if (stride == 1) {
    size_t unit = (size_t)split_len * inner_size;
    for (size_t i = 0; i < outer; ++i) {
      memcpy(output, input, unit);
      output += unit;
      if (i + 1 < outer) {
        input += in_offset;
      }
    }
    return;
  }
  size_t stride_abs = stride < 0 ? (size_t)(-(int64_t)stride) : (size_t)stride;
  size_t step = 0;
  if (split_len > 1) {
    if (stride_abs > 0 && inner_size > SIZE_MAX / stride_abs) {
      return;
    }
    step = inner_size * stride_abs;
  }
  for (size_t i = 0; i < outer; ++i) {
    const uint8_t *input_ptr = input + i * in_offset;
    for (int j = 0; j < split_len; ++j) {
      memcpy(output, input_ptr, inner_size);
      output += inner_size;
      if (j + 1 < split_len) {
        input_ptr = stride < 0 ? (input_ptr - step) : (input_ptr + step);
      }
    }
  }
}
