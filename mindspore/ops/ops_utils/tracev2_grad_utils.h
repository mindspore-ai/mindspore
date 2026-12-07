/**
 * Copyright 2026 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_OPS_OPS_UTILS_TRACEV2_GRAD_UTILS_H_
#define MINDSPORE_OPS_OPS_UTILS_TRACEV2_GRAD_UTILS_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <vector>

namespace mindspore::kernel {
struct TraceV2GradLayout {
  size_t element_count;
  size_t batch_size;
  size_t row_start;
  size_t col_start;
  size_t diagonal_size;
  size_t row_stride;
  size_t col_stride;
  size_t outer_stride;
  size_t middle_size;
  size_t middle_stride;
  size_t inner_size;
};

inline bool GetTraceV2GradElementCount(const std::vector<int64_t> &shape, size_t *count) {
  if (std::any_of(shape.begin(), shape.end(), [](int64_t dim) { return dim < 0; })) {
    return false;
  }
  if (std::find(shape.begin(), shape.end(), 0) != shape.end()) {
    *count = 0;
    return true;
  }
  *count = 1;
  for (const auto dim : shape) {
    if (*count > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim)) {
      return false;
    }
    *count *= static_cast<size_t>(dim);
  }
  return true;
}

inline bool GetTraceV2GradLayout(const std::vector<int64_t> &shape, int64_t axis1, int64_t axis2, int64_t offset,
                                TraceV2GradLayout *layout) {
  constexpr int64_t kMatrixRank = 2;
  const auto rank = static_cast<int64_t>(shape.size());
  if (rank < kMatrixRank || axis1 < -rank || axis1 >= rank || axis2 < -rank || axis2 >= rank) {
    return false;
  }
  axis1 = axis1 < 0 ? axis1 + rank : axis1;
  axis2 = axis2 < 0 ? axis2 + rank : axis2;
  if (axis1 == axis2) {
    return false;
  }

  std::vector<int64_t> batch_shape = shape;
  batch_shape[axis1] = 1;
  batch_shape[axis2] = 1;
  size_t element_count;
  size_t batch_size;
  if (!GetTraceV2GradElementCount(shape, &element_count) || !GetTraceV2GradElementCount(batch_shape, &batch_size)) {
    return false;
  }
  *layout = {};
  layout->element_count = element_count;
  layout->batch_size = batch_size;

  const auto rows = shape[axis1];
  const auto cols = shape[axis2];
  // An offset beyond the matrix gives an empty diagonal. Check before negating the offset.
  if (element_count == 0 || offset <= -rows || offset >= cols) {
    return true;
  }
  layout->row_start = offset < 0 ? static_cast<size_t>(-offset) : 0;
  layout->col_start = offset > 0 ? static_cast<size_t>(offset) : 0;
  layout->diagonal_size =
    std::min(static_cast<size_t>(rows) - layout->row_start, static_cast<size_t>(cols) - layout->col_start);

  // The two trace axes split the batch coordinates into three contiguous groups.
  const auto first_axis = std::min(axis1, axis2);
  const auto second_axis = std::max(axis1, axis2);
  layout->inner_size =
    std::accumulate(shape.begin() + second_axis + 1, shape.end(), size_t{1}, std::multiplies<size_t>());
  layout->middle_size = std::accumulate(shape.begin() + first_axis + 1, shape.begin() + second_axis, size_t{1},
                                       std::multiplies<size_t>());
  layout->middle_stride = static_cast<size_t>(shape[second_axis]) * layout->inner_size;
  const auto first_stride = layout->middle_size * layout->middle_stride;
  layout->outer_stride = static_cast<size_t>(shape[first_axis]) * first_stride;
  layout->row_stride = axis1 == first_axis ? first_stride : layout->inner_size;
  layout->col_stride = axis2 == first_axis ? first_stride : layout->inner_size;
  return true;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline size_t GetTraceV2GradBatchOffset(const TraceV2GradLayout &layout, size_t batch) {
  const auto inner = batch % layout.inner_size;
  const auto remaining = batch / layout.inner_size;
  const auto middle = remaining % layout.middle_size;
  const auto outer = remaining / layout.middle_size;
  return outer * layout.outer_stride + middle * layout.middle_stride + inner;
}

template <typename T>
void ScatterTraceV2Grad(const TraceV2GradLayout &layout, const T *dout, T *din) {
  if (layout.element_count == 0) {
    return;
  }
  std::fill_n(din, layout.element_count, static_cast<T>(0));
  if (layout.diagonal_size == 0) {
    return;
  }

  for (size_t batch = 0; batch < layout.batch_size; ++batch) {
    const auto batch_offset = GetTraceV2GradBatchOffset(layout, batch);
    for (size_t i = 0; i < layout.diagonal_size; ++i) {
      const auto row = layout.row_start + i;
      const auto col = layout.col_start + i;
      din[batch_offset + row * layout.row_stride + col * layout.col_stride] = dout[batch];
    }
  }
}
}  // namespace mindspore::kernel

#endif  // MINDSPORE_OPS_OPS_UTILS_TRACEV2_GRAD_UTILS_H_
