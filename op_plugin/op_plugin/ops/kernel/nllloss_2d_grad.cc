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
#include <torch/extension.h>

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {

extern "C" int NLLLoss2dGrad(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                             void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  auto at_grad_loss = tensors[0];
  auto at_input = tensors[1];
  auto at_target = tensors[2];
  auto at_target_int64 = at_target.to(torch::kInt64);

  c10::optional<at::Tensor> at_weight = c10::nullopt;
  if (!input_utils.IsNoneInput(3)) {
    at_weight = tensors[3];
  }

  int64_t ms_reduction = input_utils.GetIntInput(4);
  int64_t ignore_index = input_utils.GetIntInput(5);
  auto at_total_weight = tensors[6];

  auto at_output = tensors[nparam - 1];

  // Convert MindSpore reduction enum to PyTorch enum
  // MindSpore: 0=sum, 1=mean, 2=none
  // PyTorch:   0=none, 1=mean, 2=sum
  int64_t reduction;
  if (ms_reduction == 0) {
    reduction = 2;  // MS sum -> PT sum
  } else if (ms_reduction == 1) {
    reduction = 1;  // MS mean -> PT mean
  } else {
    reduction = 0;  // MS none -> PT none
  }

  // For reduction != "none" (PyTorch reduction != 0), grad_output must be a scalar.
  // MindSpore may pass non-scalar grad_output, need to sum it for compatibility.
  at::Tensor grad_loss = at_grad_loss;
  if (reduction != 0 && grad_loss.numel() != 1) {
    grad_loss = grad_loss.sum();
  }

  // Use _out version: nll_loss2d_backward_out(grad_input, grad_output, self, target, weight,
  // reduction, ignore_index, total_weight)
  at::nll_loss2d_backward_out(at_output, grad_loss, at_input, at_target_int64, at_weight, reduction, ignore_index,
                              at_total_weight);

  return 0;
}

}  // namespace aten_op
}  // namespace op_plugin
