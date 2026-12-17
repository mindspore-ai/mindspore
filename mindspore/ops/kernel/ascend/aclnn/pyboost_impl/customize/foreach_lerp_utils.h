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

#ifndef MINDSPORE_MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_FOREACH_LERP_UTILS_H_
#define MINDSPORE_MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_FOREACH_LERP_UTILS_H_

#include <algorithm>
#include <vector>
#include "ir/tensor.h"
#include "ir/value.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {

inline std::vector<tensor::TensorPtr> ForeachTupleToVector(const ValueTuplePtr &input) {
  return ConvertValueTupleToVector<tensor::TensorPtr>(input);
}

inline ShapeVector ForeachBroadcastShape(const std::vector<ShapeVector> &shapes) {
  size_t max_rank = 0;
  for (const auto &shape : shapes) {
    max_rank = std::max(max_rank, shape.size());
  }
  ShapeVector out_shape(max_rank, 1);
  for (const auto &shape : shapes) {
    const size_t offset = max_rank - shape.size();
    for (size_t i = 0; i < shape.size(); ++i) {
      const int64_t dim = shape[i];
      auto &out_dim = out_shape[offset + i];
      if (dim == 1) {
        continue;
      }
      if (out_dim == 1) {
        out_dim = dim;
      } else if (out_dim != dim) {
        MS_EXCEPTION(ValueError) << "For '_foreach_lerp', the shapes are not broadcastable, got element dim " << dim
                                 << " against " << out_dim << " in shape " << shape << ".";
      }
    }
  }
  return out_shape;
}

inline std::vector<tensor::TensorPtr> AllocForeachOutputs(
  const std::vector<std::vector<tensor::TensorPtr>> &input_lists) {
  const auto &self_list = input_lists[0];
  std::vector<tensor::TensorPtr> outputs;
  outputs.reserve(self_list.size());
  for (size_t i = 0; i < self_list.size(); ++i) {
    std::vector<ShapeVector> shapes;
    shapes.reserve(input_lists.size());
    for (const auto &list : input_lists) {
      shapes.push_back(list[i]->shape());
    }
    std::vector<tensor::TensorPtr> created;
    PyBoostUtils::CreateOutputTensor(self_list[i]->data_type(), ForeachBroadcastShape(shapes), &created);
    outputs.push_back(created[0]);
  }
  return outputs;
}

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_FOREACH_LERP_UTILS_H_
