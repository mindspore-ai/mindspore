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

#ifndef MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_UPSAMPLE_NEAREST_UTILS_H_
#define MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_UPSAMPLE_NEAREST_UTILS_H_

#include <algorithm>

#include "ir/dtype/type_id.h"
#include "utils/ms_context.h"
#include "utils/shape_utils.h"

namespace mindspore::kernel {
inline bool IsUpsampleNearestEmptyBatch(const ShapeVector &shape) {
  return shape.size() > 1 && shape.front() == 0 &&
         std::all_of(shape.begin() + 1, shape.end(), [](int64_t dim) { return dim > 0; });
}

inline bool CanSkipUpsampleNearestEmptyBatch(const ShapeVector &input, const ShapeVector &output, TypeId dtype,
                                            bool is_grad = false) {
  if (input.size() != output.size() || !IsUpsampleNearestEmptyBatch(input) || !IsUpsampleNearestEmptyBatch(output) ||
      input[1] != output[1]) {
    return false;
  }

  // Preserve the dtype checks normally performed by ACLNN before skipping the call.
  if (dtype == kNumberTypeBFloat16) {
    const auto soc = MsContext::GetInstance()->ascend_soc_version();
    return soc == "ascend910b" || soc == "ascend910_93" || soc == "ascend950";
  }
  return dtype == kNumberTypeFloat16 || dtype == kNumberTypeFloat32 ||
         (!is_grad && (dtype == kNumberTypeUInt8 || dtype == kNumberTypeFloat64 || dtype == kNumberTypeDouble));
}
}  // namespace mindspore::kernel

#endif  // MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_UPSAMPLE_NEAREST_UTILS_H_
