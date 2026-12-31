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

#include <memory>
#include <optional>
#include <vector>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- installed MindSpore SDK
#include "omni_training_custom_ops/bindings.h"

namespace mindspore::msa::omni_training_custom_ops {
namespace {
std::vector<ms::Tensor> AggregateHiddenGrad(const ms::Tensor &grad_output, const ms::Tensor &input,
                                            const ms::Tensor &weight, const std::optional<ms::Tensor> &mask) {
  if (input.shape().size() != 3 || weight.shape().size() != 2 || grad_output.shape() != input.shape()) {
    MS_LOG(EXCEPTION) << "npu_aggregate_hidden_grad expects grad_output and input in (S, B, H) and weight in (3, H).";
  }
  ms::Tensor grad_input(input.data_type(), input.shape());
  ms::Tensor grad_weight(input.data_type(), weight.shape());
  auto runner = std::make_shared<ms::pynative::AclnnOpRunner>("AiInfraAggregateHiddenGrad");
  runner->SetLaunchFunc(
    LAUNCH_ACLNN_FUNC(aclnnAiInfraAggregateHiddenGrad, grad_output, input, weight, mask, grad_input, grad_weight));
  std::vector<ms::Tensor> inputs{grad_output, input, weight};
  if (mask.has_value()) {
    inputs.push_back(mask.value());
  }
  runner->Run(inputs, {grad_input, grad_weight});
  return {grad_input, grad_weight};
}
}  // namespace

void RegisterAggregateHiddenGrad(pybind11::module_ &module) {
  module.def("npu_aggregate_hidden_grad", PYBOOST_CALLER(2, AggregateHiddenGrad));
}
}  // namespace mindspore::msa::omni_training_custom_ops
