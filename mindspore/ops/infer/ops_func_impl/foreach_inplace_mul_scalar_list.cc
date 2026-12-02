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

#include "infer/ops_func_impl/foreach_inplace_mul_scalar_list.h"

#include <algorithm>
#include <iterator>

namespace mindspore::ops {
ShapeArray ForeachInplaceMulScalarListFuncImpl::InferShape(const PrimitivePtr &, const InferInfoPtrList &inputs) const {
  const auto tensors = inputs[0]->GetSequenceElements();
  if (tensors.empty()) {
    MS_EXCEPTION(RuntimeError) << "For '_foreach_mul_', Tensor list must have at least one tensor.";
  }
  ShapeArray shapes;
  std::transform(tensors.begin(), tensors.end(), std::back_inserter(shapes),
                 [](const auto &tensor) { return tensor->GetShape(); });
  return shapes;
}

TypeIdList ForeachInplaceMulScalarListFuncImpl::InferType(const PrimitivePtr &, const InferInfoPtrList &inputs) const {
  TypeIdList types;
  const auto tensors = inputs[0]->GetSequenceElements();
  std::transform(tensors.begin(), tensors.end(), std::back_inserter(types),
                 [](const auto &tensor) { return tensor->GetType(); });
  return types;
}
}  // namespace mindspore::ops
