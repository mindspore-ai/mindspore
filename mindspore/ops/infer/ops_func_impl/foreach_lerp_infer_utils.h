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

#ifndef MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_FOREACH_LERP_INFER_UTILS_H_
#define MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_FOREACH_LERP_INFER_UTILS_H_

#include <vector>
#include "abstract/dshape.h"
#include "utils/check_convert_utils.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "ops/ops_func_impl/op_func_impl.h"

namespace mindspore {
namespace ops {
namespace foreach_lerp_utils {
inline std::vector<InferInfoPtr> GetSequence(const PrimitivePtr &primitive, const InferInfoPtr &input,
                                             const char *arg_name) {
  if (MS_UNLIKELY(!input->IsSequence())) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name() << "', '" << arg_name
                            << "' must be a tuple or list of Tensors.";
  }
  if (MS_UNLIKELY(input->IsDynamicSequence())) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', dynamic-length '" << arg_name
                             << "' is not supported.";
  }
  auto elements = input->GetSequenceElements();
  if (MS_UNLIKELY(elements.empty())) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', '" << arg_name << "' must not be empty.";
  }
  return elements;
}

inline void CheckSameLength(const PrimitivePtr &primitive, size_t self_len, size_t other_len) {
  if (MS_UNLIKELY(self_len != other_len)) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', 'self', 'tensors1' and 'weight' must have the same length, but got " << self_len
                             << " and " << other_len << ".";
  }
}

inline void CheckBroadcastEqualsSelf(const PrimitivePtr &primitive, const ShapeVector &broadcast,
                                     const ShapeVector &self, size_t index) {
  if (IsDynamicRank(broadcast) || IsDynamicRank(self)) {
    return;
  }
  bool mismatched = broadcast.size() != self.size();
  if (!mismatched) {
    for (size_t d = 0; d < self.size(); ++d) {
      if (self[d] != abstract::Shape::kShapeDimAny && broadcast[d] != abstract::Shape::kShapeDimAny &&
          self[d] != broadcast[d]) {
        mismatched = true;
        break;
      }
    }
  }
  if (MS_UNLIKELY(mismatched)) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', in-place update requires the broadcasted shape "
                             << "to equal 'self[" << index << "]', but got " << broadcast << " and " << self << ".";
  }
}
}  // namespace foreach_lerp_utils
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_FOREACH_LERP_INFER_UTILS_H_
