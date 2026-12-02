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

#include "infer/ops_func_impl/foreach_add_tensor.h"
#include <algorithm>
#include <iterator>
#include "infer/ops_func_impl/foreach_add_utils.h"

namespace mindspore::ops {
ShapeArray ForeachAddTensorFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &inputs) const {
  const auto tensors = inputs[0]->GetSequenceElements();
  foreach_add_internal::CheckSize(tensors.size());
  ShapeArray shapes;
  if (!inputs[1]->GetShape().empty()) {
    MS_EXCEPTION(RuntimeError) << "For '_foreach_add', scalar tensor expected to be 0 dim.";
  }
  std::transform(tensors.begin(), tensors.end(), std::back_inserter(shapes),
                 [](const auto &tensor) { return tensor->GetShape(); });
  return shapes;
}

TypeIdList ForeachAddTensorFuncImpl::InferType(const PrimitivePtr &, const InferInfoPtrList &inputs) const {
  const auto tensors = inputs[0]->GetSequenceElements();
  foreach_add_internal::CheckSize(tensors.size());
  TypeIdList types;
  std::transform(tensors.begin(), tensors.end(), std::back_inserter(types),
                 [&inputs](const auto &tensor) { return foreach_add_internal::TensorResultType(tensor, inputs[1]); });
  return types;
}
}  // namespace mindspore::ops
