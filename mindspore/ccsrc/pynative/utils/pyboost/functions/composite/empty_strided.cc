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

#include "include/pynative/utils/pyboost/functions/composite/empty_strided.h"
#include <algorithm>
#include <limits>
#include <memory>
#include <vector>
#include "include/pynative/utils/pyboost/npu_storage_format.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "include/pynative/utils/pyboost/functions/composite/composite_utils.h"
#include "include/pynative/utils/runtime/op_runner.h"
#include "view/view_strides_calculator.h"
#include "utils/current_state.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
// A strided allocation spans storage, not necessarily the product of its logical dimensions.
int64_t GetStorageElements(const ShapeVector &size, const ShapeVector &stride, TypeId dtype) {
  if (size.size() != stride.size()) {
    MS_EXCEPTION(ValueError) << "For 'empty_strided', size and stride must have the same length.";
  }
  for (size_t i = 0; i < size.size(); ++i) {
    if (size[i] < 0 || stride[i] < 0) {
      MS_EXCEPTION(ValueError) << "For 'empty_strided', size and stride must be non-negative, but got " << size
                               << " and " << stride << ".";
    }
  }
  const auto item_size = GetTypeByte(TypeIdToType(dtype));
  if (item_size == 0) {
    MS_EXCEPTION(TypeError) << "For 'empty_strided', dtype must be a numeric or boolean type.";
  }
  int64_t numel = 1;
  for (const auto dim : size) {
    if (numel != 0 && dim > std::numeric_limits<int64_t>::max() / numel) {
      MS_EXCEPTION(ValueError) << "For 'empty_strided', the logical number of elements overflows.";
    }
    numel *= dim;
  }
  if (numel == 0) {
    return 0;
  }
  const auto limit = std::numeric_limits<int64_t>::max() / static_cast<int64_t>(item_size);
  int64_t elements = 1;
  for (size_t i = 0; i < size.size(); ++i) {
    if (size[i] > 1 && stride[i] > (limit - elements) / (size[i] - 1)) {
      MS_EXCEPTION(ValueError) << "For 'empty_strided', the requested storage size overflows.";
    }
    elements += (size[i] - 1) * stride[i];
  }
  return elements;
}
}  // namespace

tensor::TensorPtr empty_strided(const ValueTuplePtr &size, const ValueTuplePtr &stride,
                                const std::optional<Int64ImmPtr> &dtype, const std::optional<Int64ImmPtr> &device,
                                const std::optional<BoolImmPtr> &pin_memory) {
  const auto output_shape = GetShape(size);
  const auto output_stride = GetShape(stride);
  const auto data_type = GetDataType(nullptr, dtype);
  const ShapeVector storage_shape{GetStorageElements(output_shape, output_stride, data_type)};
  const auto device_type = GetDeviceName(nullptr, device);
  auto storage_info = std::make_shared<TensorStorageInfo>(output_shape, output_stride, storage_shape, ShapeVector{1},
                                                          ops::IsContiguous(output_shape, output_stride));
  std::vector<tensor::TensorPtr> storage;
  if (device_type == device::DeviceType::kMeta) {
    PyBoostUtils::CreateMetaOutputTensor(data_type, output_shape, &storage);
    storage[0]->set_storage_info(storage_info);
    return storage[0];
  }
  auto device_ctx = runtime::OpRunner::GetDeviceContext(device_type);
  MS_EXCEPTION_IF_NULL(device_ctx);
  PyBoostUtils::CreateOutputTensor(data_type, storage_shape, &storage);
  PyBoostUtils::PrepareOpOutputs(device_ctx, CurrentStream::id(), storage);
  if (pin_memory.has_value() && pin_memory.value()->value()) {
    HandlePinMemory(storage, device_type);
  }
  std::vector<tensor::TensorPtr> outputs;
  PyBoostUtils::CreateOutputTensor(device_ctx, storage[0], storage_info, &outputs);
  // TorchNPU starts with the logical layout. Only a span exceeding numel needs a flat allocation.
  // Keep the physical capacity in ori_shape for stride and bounds calculations.
  if (device_type == device::DeviceType::kAscend && LongToSize(storage_shape[0]) <= outputs[0]->DataSize()) {
    tensor::SetNpuStorageFormat(outputs[0], tensor::NpuStorageFormatForRank(output_shape.size()));
  }
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
    [storage, device_ctx]() { PyBoostUtils::MallocOpOutputs(device_ctx, storage); }));
  return outputs[0];
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
