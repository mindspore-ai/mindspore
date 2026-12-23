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

#ifndef MINDSPORE_OPS_INFER_OPS_FUNC_IMPL_FOREACH_ADD_UTILS_H_
#define MINDSPORE_OPS_INFER_OPS_FUNC_IMPL_FOREACH_ADD_UTILS_H_
#include "ops/ops_func_impl/op_func_impl.h"
#include "mindspore/ops/ops_utils/op_utils.h"

namespace mindspore::ops::foreach_add_internal {
inline void CheckSize(size_t size) {
  if (size == 0) {
    MS_EXCEPTION(RuntimeError) << "For '_foreach_add', Tensor list must have at least one tensor.";
  }
}

inline void CheckEqualSize(size_t first, size_t second) {
  CheckSize(first);
  if (first != second) {
    MS_EXCEPTION(RuntimeError) << "For '_foreach_add', sequences must have the same number of elements.";
  }
}

inline TypeId ScalarResultType(TypeId input, TypeId scalar) {
  // Python floating Scalars use the default floating dtype for category promotion,
  // independently of their FP64 value representation in ScalarList descriptors.
  const auto weak_type = scalar == kNumberTypeFloat64 ? kNumberTypeFloat32 : scalar;
  return PromoteTensorScalarType(input, weak_type);
}

inline TypeId TensorResultType(const InferInfoPtr &first, const InferInfoPtr &second) {
  const auto first_type = first->GetType();
  const auto second_type = second->GetType();
  const bool first_scalar = first->GetShape().empty();
  const bool second_scalar = second->GetShape().empty();
  if (first_scalar && !second_scalar) {
    return PromoteTensorScalarType(second_type, first_type);
  }
  if (!first_scalar && second_scalar) {
    return PromoteTensorScalarType(first_type, second_type);
  }
  return PromoteType(first_type, second_type, "_foreach_add");
}
}  // namespace mindspore::ops::foreach_add_internal
#endif  // MINDSPORE_OPS_INFER_OPS_FUNC_IMPL_FOREACH_ADD_UTILS_H_
