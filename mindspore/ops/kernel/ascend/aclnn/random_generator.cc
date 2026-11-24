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

#include "kernel/ascend/aclnn/random_generator.h"
#include <mutex>
#include "kernel/ascend/acl_ir/op_api_convert.h"

namespace mindspore::kernel {
namespace {
uint64_t CounterOffset(uint64_t elements, uint64_t unroll) {
  if (elements == 0) return 0;
  auto grid = std::min<uint64_t>((elements - 1) / 256 + 1, 624);
  return ((elements - 1) / (256 * grid * unroll) + 1) * 4;
}
uint64_t Elements(const ShapeVector &shape) {
  uint64_t result = 1;
  for (auto dim : shape) {
    if (dim < 0 || (dim > 0 && result > std::numeric_limits<uint64_t>::max() / dim)) {
      MS_EXCEPTION(ValueError) << "Random operator requires a concrete, non-overflowing shape.";
    }
    result *= dim;
  }
  return result;
}
bool Index32(const ShapeVector &shape, const ShapeVector &strides, uint64_t bytes) {
  if (Elements(shape) > INT32_MAX) return false;
  uint64_t extent = 1;
  for (size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] > 1) {
      auto stride = static_cast<uint64_t>(std::abs(strides[i]));
      // Saturate at INT32_MAX without overflowing the byte extent.
      auto limit = (INT32_MAX - extent) / bytes / (shape[i] - 1);
      if (stride > limit) return false;
      extent += (shape[i] - 1) * stride * bytes;
    }
  }
  return true;
}
uint64_t SplitOffset(ShapeVector shape, const ShapeVector &strides, uint64_t bytes, uint64_t unroll) {
  if (Index32(shape, strides, bytes)) return CounterOffset(Elements(shape), unroll);
  int split = -1;
  long double max_extent = -1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    long double extent = (shape[i] - 1) * static_cast<long double>(std::abs(strides[i])) * bytes;
    if (shape[i] >= 2 && extent > max_extent) {
      split = i;
      max_extent = extent;
    }
  }
  if (split < 0) return CounterOffset(Elements(shape), unroll);
  auto left = shape;
  left[split] /= 2;
  shape[split] -= left[split];
  return SplitOffset(left, strides, bytes, unroll) + SplitOffset(shape, strides, bytes, unroll);
}
}  // namespace

void EnsurePytorchRandomModeInitialized() {
  if (!ascend_soc::IsAclnnOnly()) return;
  static std::once_flag once;
  std::call_once(once, [] {
    using SetMode = int32_t (*)(int32_t);
    auto set_mode = reinterpret_cast<SetMode>(device::ascend::GetOpApiFunc("aclnnSetPytorchRandom"));
    if (set_mode == nullptr) return;  // Same fallback as op-plugin.
    auto status = set_mode(1);
    if (status != 0) MS_LOG(EXCEPTION) << "aclnnSetPytorchRandom failed: " << status;
  });
}

uint64_t RandomIncrement(const ShapeVector &shape, const ShapeVector &strides, TypeId dtype,
                         std::optional<uint64_t> range) {
  if (!ascend_soc::IsAclnnOnly()) return 12;
  auto elements = Elements(shape);
  if (elements == 0) return 0;
  uint64_t unroll = range.has_value() ? (range.value() >= 268435456 ? 2 : 4) : (dtype == kNumberTypeInt64 ? 2 : 4);
  auto increment = CounterOffset(elements, unroll);
  auto bytes = GetTypeByte(TypeIdToType(dtype));
  if (shape.size() != strides.size()) MS_LOG(EXCEPTION) << "Random operator shape/stride rank mismatch.";
  if (!Index32(shape, strides, bytes)) increment += SplitOffset(shape, strides, bytes, unroll);
  return increment;
}
}  // namespace mindspore::kernel
