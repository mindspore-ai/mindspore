/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "cpu_kernel/utils/fft_helper.h"
#include <algorithm>
#include <iterator>
#include <numeric>
#include "utils/kernel_util.h"

namespace aicpu {
namespace {
bool ReadFftVector(const Tensor *tensor, int64_t rank, std::vector<int64_t> *values) {
  if (tensor == nullptr) {
    return true;
  }
  const int64_t *data;
  int64_t count;
  if (!GetInt64TensorData(tensor, &data, &count) || count > rank) {
    return false;
  }
  if (count != 0) {
    values->assign(data, data + count);
  }
  return true;
}
}  // namespace

bool IsForwardOp(const std::string &op_name) {
  static const std::vector<std::string> forward_op_name = {"FFT",  "FFT2",  "FFTN",  "RFFT", "RFFT2", "RFFTN",
                                                           "HFFT", "HFFT2", "HFFTN", "DCT",  "DCTN"};
  bool is_forward_op = std::any_of(forward_op_name.begin(), forward_op_name.end(),
                                   [&op_name](const std::string &forward_op) { return op_name == forward_op; });
  return is_forward_op;
}

bool GetFftElementCount(CpuKernelContext &ctx, const std::vector<int64_t> &shape, int64_t *count) {
  *count = 1;
  for (const auto extent : shape) {
    if (extent <= 0 || !MulWithoutOverflow(ctx, *count, extent, *count)) {
      return false;
    }
  }
  return true;
}

bool GetFftAxesAndLengths(const std::vector<int64_t> &shape, const Tensor *axis_tensor, const Tensor *length_tensor,
                          std::vector<int64_t> *axes, std::vector<int64_t> *lengths) {
  const auto rank = static_cast<int64_t>(shape.size());
  if (rank == 0 || !ReadFftVector(axis_tensor, rank, axes) || !ReadFftVector(length_tensor, rank, lengths)) {
    return false;
  }
  if (axes->empty()) {
    axes->resize(lengths->empty() ? shape.size() : lengths->size());
    std::iota(axes->begin(), axes->end(), rank - static_cast<int64_t>(axes->size()));
  }
  std::vector<bool> seen(shape.size(), false);
  for (auto &axis : *axes) {
    if (!NormalizeKernelAxis(rank, &axis) || seen[axis]) {
      return false;
    }
    seen[axis] = true;
  }
  if (lengths->empty()) {
    std::transform(axes->begin(), axes->end(), std::back_inserter(*lengths),
                   [&shape](int64_t axis) { return shape[axis]; });
  }
  return axes->size() == lengths->size() &&
         std::all_of(lengths->begin(), lengths->end(), [](int64_t length) { return length > 0; });
}

bool CheckFftTensorSize(const Tensor *tensor) {
  const int64_t size = tensor->CalcDataSizeByShape();
  return size >= 0 && static_cast<uint64_t>(size) <= tensor->GetDataSize();
}

double GetNormalized(int64_t element_nums, NormMode norm_type, bool forward) {
  double result = 1.0;
  if (norm_type == NormMode::ORTHO) {
    result = 1.0 / sqrt(static_cast<double>(element_nums));
  }
  if (forward && norm_type == NormMode::FORWARD) {
    result = 1.0 / element_nums;
  }
  if (!forward && norm_type == NormMode::BACKWARD) {
    result = 1.0 / element_nums;
  }
  return result;
}

}  // namespace aicpu
