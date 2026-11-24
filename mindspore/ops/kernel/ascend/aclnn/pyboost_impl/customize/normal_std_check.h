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

#ifndef MINDSPORE_KERNEL_ASCEND_ACLNN_PYBOOST_NORMAL_STD_CHECK_H_
#define MINDSPORE_KERNEL_ASCEND_ACLNN_PYBOOST_NORMAL_STD_CHECK_H_

#include <memory>
#include "ir/tensor.h"
#include "include/pynative/utils/pyboost/auto_generate/min.h"
#include "include/pynative/utils/pyboost/auto_generate/greater_equal_scalar.h"
#include "include/pynative/utils/pyboost/functions/auto_grad_guard.h"
#include "include/pynative/utils/pyboost/op_register.h"
#include "ops_utils/op_utils.h"
#include "utils/value_utils.h"

namespace mindspore::kernel::pyboost {
inline void CheckNormalTensorStd(const TensorPtr &std) {
  if (std->data_type() == kNumberTypeComplex64 || std->data_type() == kNumberTypeComplex128) {
    MS_EXCEPTION(RuntimeError) << "normal expects standard deviation to be non-complex";
  }
  if (std->DataSize() == 0) {
    return;
  }
  RequireGradGuard guard(false);
  // Match PTA's std.min().ge(0).item<bool>(); only the scalar predicate is copied to host.
  auto min_op = CREATE_PYBOOST_OP(Min, device::DeviceType::kAscend);
  auto minimum = min_op->Call(std);
  auto ge_op = CREATE_PYBOOST_OP(GreaterEqualScalar, device::DeviceType::kAscend);
  auto nonnegative = ge_op->Call(minimum, std::make_shared<Int64Imm>(0));
  auto predicate = nonnegative->cpu();
  if (!*static_cast<const bool *>(predicate->data_c())) {
    MS_EXCEPTION(RuntimeError) << "normal expects all elements of std >= 0.0";
  }
}

inline void CheckNormalScalarStd(const ScalarPtr &std) {
  // Use the existing scalar recovery policy before the ACLNN float cast.
  const auto value = std->isa<FP32Imm>() ? ops::GetDoubleValueFromScalar(std->cast<FP32ImmPtr>())
                                         : GetScalarCastValue<double>("normal", std);
  if (!(value >= 0.0)) {
    MS_EXCEPTION(RuntimeError) << "normal expects std >= 0.0, but found std " << value;
  }
}
}  // namespace mindspore::kernel::pyboost
#endif  // MINDSPORE_KERNEL_ASCEND_ACLNN_PYBOOST_NORMAL_STD_CHECK_H_
