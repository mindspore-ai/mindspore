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

#ifndef MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_NPU_SWIGLU_BACKWARD_MX_QUANT_WITH_DUAL_AXIS_H_
#define MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_NPU_SWIGLU_BACKWARD_MX_QUANT_WITH_DUAL_AXIS_H_
#include <optional>
#include <tuple>
#include "ir/scalar.h"
#include "ir/tensor.h"
#include "ir/value.h"

namespace mindspore::kernel::pyboost {
using NpuSwigluBackwardMxQuantWithDualAxisOutputs =
  std::tuple<tensor::TensorPtr, tensor::TensorPtr, tensor::TensorPtr, tensor::TensorPtr>;
NpuSwigluBackwardMxQuantWithDualAxisOutputs NpuSwigluBackwardMxQuantWithDualAxisAscendCustomize(
  const tensor::TensorPtr &x, const tensor::TensorPtr &y_grad, const std::optional<tensor::TensorPtr> &group_index,
  const BoolImmPtr &activate_left, const StringImmPtr &round_mode, const Int64ImmPtr &scale_alg,
  const Int64ImmPtr &dst_type, const FP32ImmPtr &dst_type_max);
}  // namespace mindspore::kernel::pyboost
#endif  // MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_NPU_SWIGLU_BACKWARD_MX_QUANT_WITH_DUAL_AXIS_H_
