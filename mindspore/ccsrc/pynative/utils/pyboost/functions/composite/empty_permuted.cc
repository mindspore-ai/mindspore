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

#include "include/pynative/utils/pyboost/functions/composite/empty_permuted.h"
#include <algorithm>
#include <limits>
#include <vector>
#include "include/pynative/utils/pyboost/functions/composite/empty.h"
#include "include/pynative/utils/pyboost/functions/composite/composite_utils.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "include/pynative/utils/runtime/op_runner.h"
#include "view/as_strided_strides_calc.h"
#include "utils/check_convert_utils.h"

namespace mindspore::kernel::pyboost {
tensor::TensorPtr empty_permuted(const ValueTuplePtr &size, const ValueTuplePtr &physical_layout,
                                 const std::optional<Int64ImmPtr> &dtype, const std::optional<Int64ImmPtr> &device,
                                 const std::optional<BoolImmPtr> &pin_memory) {
  const auto shape = GetShape(size);
  const auto layout = GetShape(physical_layout);
  const auto rank = shape.size();
  if (layout.size() != rank) {
    MS_EXCEPTION(RuntimeError) << "For empty_permuted, size and physical_layout must have the same length.";
  }
  std::vector<bool> seen(rank, false);
  ShapeVector physical_shape(rank);
  std::vector<size_t> axes(rank);
  for (size_t i = 0; i < rank; ++i) {
    const auto dim = layout[i];
    if (dim < 0 || dim >= static_cast<int64_t>(rank)) {
      MS_EXCEPTION(RuntimeError) << "For empty_permuted, physical_layout dimension out of range: " << dim;
      return nullptr;
    }
    const auto axis = static_cast<size_t>(dim);
    axes[i] = axis;
    if (seen[axis]) {
      MS_EXCEPTION(RuntimeError) << "For empty_permuted, duplicate dimensions in physical_layout are not allowed.";
    }
    seen[axis] = true;
    if (shape[axis] < 0) {
      MS_EXCEPTION(ValueError) << "For empty_permuted, size dimensions must be non-negative, but got " << shape[axis];
    }
    physical_shape[i] = shape[axis];
  }
  // ATen allocates a contiguous physical shape, then inversely permutes its strides.
  // Zero dimensions contribute one to dense strides, as for contiguous empty tensors.
  ShapeVector strides(rank);
  int64_t stride = 1;
  for (size_t i = rank; i > 0; --i) {
    const auto axis = axes[i - 1];
    strides[axis] = stride;
    if (i == 1) {
      break;
    }
    const auto extent = std::max<int64_t>(shape[axis], 1);
    if (stride > std::numeric_limits<int64_t>::max() / extent) {
      MS_EXCEPTION(ValueError) << "For empty_permuted, tensor size or stride overflows int64.";
    }
    stride *= extent;
  }
  const auto pinned = pin_memory.value_or(std::make_shared<BoolImm>(false));
  const auto physical = empty(MakeValue(physical_shape)->cast<ValueTuplePtr>(), dtype, device, pinned);
  // A factory's explicit device controls both allocation and its output view. Calling
  // the generic view dispatcher here would otherwise use the current context device.
  const auto device_context = runtime::OpRunner::GetDeviceContext(GetDeviceName(nullptr, device));
  auto view_info = ops::AsStridedBasicTypeCalc(physical, shape, strides, 0);
  std::vector<tensor::TensorPtr> outputs;
  PyBoostUtils::CreateOutputTensor(device_context, physical, view_info, &outputs);
  return outputs[0];
}
}  // namespace mindspore::kernel::pyboost
