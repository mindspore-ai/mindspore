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

#include "view/as_strided_strides_calc.h"
#include <algorithm>
#include <limits>
#include <vector>
#include <memory>
#include "device_address/device_address.h"

namespace mindspore::ops {
namespace {
int64_t AsStridedStorageCapacity(const tensor::TensorPtr &input_tensor, const ShapeVector &original_shape,
                                 int64_t item_size) {
  int64_t capacity = 0;
  if (input_tensor->device_address() != nullptr) {
    capacity = static_cast<int64_t>(input_tensor->device_address()->GetSize() / item_size);
  } else if (!HasZero(original_shape)) {
    capacity = 1;
    for (const auto dim : original_shape) {
      if (dim < 0 || dim > std::numeric_limits<int64_t>::max() / capacity) {
        MS_EXCEPTION(RuntimeError) << "For AsStrided, input storage size calculation overflowed.";
      }
      capacity *= dim;
    }
  }
  return capacity;
}
}  // namespace

TensorStorageInfoPtrList AsStridedBasicTypeCalc(const tensor::TensorPtr &input_tensor, const std::vector<int64_t> &size,
                                                const std::vector<int64_t> &stride,
                                                const std::optional<int64_t> &storage_offset) {
  MS_EXCEPTION_IF_NULL(input_tensor);
  if (size.size() != stride.size()) {
    MS_EXCEPTION(RuntimeError) << "For AsStrided, mismatch in length of strides and shape.";
  }
  if (std::any_of(size.begin(), size.end(), [](int64_t dim) { return dim < 0; })) {
    MS_EXCEPTION(RuntimeError) << "For AsStrided, size must be nonnegative, but got " << size;
  }
  if (std::any_of(stride.begin(), stride.end(), [](int64_t step) { return step < 0; })) {
    MS_EXCEPTION(RuntimeError) << "For AsStrided, negative strides are not supported, but got " << stride;
  }
  const auto old_tensor_info = GetOldTensorInfo(input_tensor);
  const auto offset = storage_offset.value_or(static_cast<int64_t>(old_tensor_info->old_offset));
  if (offset < 0) {
    MS_EXCEPTION(RuntimeError) << "For AsStrided, invalid storage offset " << offset;
  }
  const bool empty = std::find(size.begin(), size.end(), 0) != size.end();
  uint64_t numel = 1;
  for (const auto dim : size) {
    if (numel != 0 && static_cast<uint64_t>(dim) > std::numeric_limits<uint64_t>::max() / numel) {
      MS_EXCEPTION(RuntimeError) << "For AsStrided, numel: integer multiplication overflow.";
    }
    numel *= static_cast<uint64_t>(dim);
  }
  if (numel > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    MS_EXCEPTION(RuntimeError) << "For AsStrided, numel: integer multiplication overflow.";
  }
  // Empty views do not access storage, even when their offset exceeds its size.
  if (!empty) {
    const auto item_size = static_cast<int64_t>(GetTypeByte(TypeIdToType(input_tensor->data_type())));
    const auto max_elements = std::numeric_limits<int64_t>::max() / item_size;
    int64_t required = 1;
    for (size_t i = 0; i < size.size(); ++i) {
      if (size[i] > 1 && stride[i] > (max_elements - required) / (size[i] - 1)) {
        MS_EXCEPTION(RuntimeError) << "For AsStrided, storage size calculation overflowed with sizes=" << size
                                   << " and strides=" << stride;
      }
      required += (size[i] - 1) * stride[i];
    }
    if (offset > max_elements - required) {
      MS_EXCEPTION(RuntimeError) << "For AsStrided, storage size calculation overflowed with offset=" << offset;
    }
    required += offset;
    // Views share the device address. Its byte size also handles dtype-reinterpreting
    // views, whose storage capacity is not necessarily the product of ori_shape.
    const auto capacity = AsStridedStorageCapacity(input_tensor, old_tensor_info->ori_shape, item_size);
    if (required > capacity) {
      MS_EXCEPTION(RuntimeError) << "For AsStrided, sizes " << size << ", strides " << stride << ", storage offset "
                                 << offset << " are out of bounds for storage of size " << capacity;
    }
  }
  auto new_storage_info =
    std::make_shared<TensorStorageInfo>(size, stride, offset, old_tensor_info->ori_shape, old_tensor_info->ori_strides,
                                        empty || IsContiguous(size, stride));
  return {new_storage_info};
}
}  // namespace mindspore::ops
