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

#include "kernel/ascend/aclnn/pyboost_impl/customize/fused_adamw_inplace.h"
#include "include/pynative/utils/pyboost/functions/auto_generate/functions.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"

namespace mindspore::kernel::pyboost {
std::vector<tensor::TensorPtr> FusedAdamWInplaceAscendCustomize(
  const ValueTuplePtr &params, const ValueTuplePtr &grads, const ValueTuplePtr &exp_avgs,
  const ValueTuplePtr &exp_avg_sqs, const ValueTuplePtr &max_exp_avg_sqs, const ValueTuplePtr &state_steps,
  const FP32ImmPtr &lr, const FP32ImmPtr &beta1, const FP32ImmPtr &beta2, const FP32ImmPtr &weight_decay,
  const FP32ImmPtr &eps, const BoolImmPtr &amsgrad, const BoolImmPtr &maximize,
  const std::optional<tensor::TensorPtr> &grad_scale, const std::optional<tensor::TensorPtr> &found_inf) {
  const auto parameters = ConvertValueTupleToVector<TensorPtr>(params);
  const auto gradients = ConvertValueTupleToVector<TensorPtr>(grads);
  const auto moments = ConvertValueTupleToVector<TensorPtr>(exp_avgs);
  const auto variances = ConvertValueTupleToVector<TensorPtr>(exp_avg_sqs);
  const auto max_variances = ConvertValueTupleToVector<TensorPtr>(max_exp_avg_sqs);
  const auto steps = ConvertValueTupleToVector<TensorPtr>(state_steps);
  const auto size = parameters.size();
  if (gradients.size() != size || moments.size() != size || variances.size() != size || steps.size() != size ||
      (!max_variances.empty() && max_variances.size() != size)) {
    MS_EXCEPTION(RuntimeError) << "For '_fused_adamw_', the size of tensor list should be same.";
  }
  if (size != 0) {
    const auto common_address = parameters.front()->device_address();
    MS_EXCEPTION_IF_NULL(common_address);
    for (const auto *tensors : {&parameters, &gradients, &moments, &variances, &max_variances, &steps}) {
      for (const auto &tensor : *tensors) {
        const auto address = tensor->device_address();
        MS_EXCEPTION_IF_NULL(address);
        if (address->GetDeviceType() != common_address->GetDeviceType() ||
            address->device_id() != common_address->device_id()) {
          MS_EXCEPTION(RuntimeError) << "For '_fused_adamw_', expected all tensors to be on the same device.";
        }
      }
    }
  }
  const auto lr_value = GetValue<float>(lr);
  const auto beta1_value = GetValue<float>(beta1);
  const auto beta2_value = GetValue<float>(beta2);
  const auto decay_value = GetValue<float>(weight_decay);
  const auto eps_value = GetValue<float>(eps);
  const auto amsgrad_value = GetValue<bool>(amsgrad);
  const auto maximize_value = GetValue<bool>(maximize);
  // The fixed PTA scalar-lr NPU kernel accepts but does not consume these AMP tensors.
  (void)grad_scale;
  (void)found_inf;
  for (size_t i = 0; i < size; ++i) {
    auto step = sub_scalar(steps[i], std::make_shared<Int64Imm>(1), std::make_shared<Int64Imm>(1));
    TensorToDevice(parameters[i], moments[i], variances[i], gradients[i], step);
    if (max_variances.empty()) {
      DISPATCH_ACLNN(aclnnApplyAdamWV2, parameters[i], moments[i], variances[i], nullptr, gradients[i], step, lr_value,
                     beta1_value, beta2_value, decay_value, eps_value, amsgrad_value, maximize_value);
    } else {
      TensorToDevice(max_variances[i]);
      DISPATCH_ACLNN(aclnnApplyAdamWV2, parameters[i], moments[i], variances[i], max_variances[i], gradients[i], step,
                     lr_value, beta1_value, beta2_value, decay_value, eps_value, amsgrad_value, maximize_value);
    }
  }
  return parameters;
}
}  // namespace mindspore::kernel::pyboost
