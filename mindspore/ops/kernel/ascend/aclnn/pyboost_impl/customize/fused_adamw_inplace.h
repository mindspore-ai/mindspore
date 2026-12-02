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

#ifndef MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_FUSED_ADAMW_INPLACE_H_
#define MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_FUSED_ADAMW_INPLACE_H_

#include <optional>
#include <vector>
#include "ir/tensor.h"
#include "ir/value.h"

namespace mindspore::kernel::pyboost {
std::vector<tensor::TensorPtr> FusedAdamWInplaceAscendCustomize(
  const ValueTuplePtr &params, const ValueTuplePtr &grads, const ValueTuplePtr &exp_avgs,
  const ValueTuplePtr &exp_avg_sqs, const ValueTuplePtr &max_exp_avg_sqs, const ValueTuplePtr &state_steps,
  const FP32ImmPtr &lr, const FP32ImmPtr &beta1, const FP32ImmPtr &beta2, const FP32ImmPtr &weight_decay,
  const FP32ImmPtr &eps, const BoolImmPtr &amsgrad, const BoolImmPtr &maximize,
  const std::optional<tensor::TensorPtr> &grad_scale, const std::optional<tensor::TensorPtr> &found_inf);
}  // namespace mindspore::kernel::pyboost
#endif  // MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_FUSED_ADAMW_INPLACE_H_
