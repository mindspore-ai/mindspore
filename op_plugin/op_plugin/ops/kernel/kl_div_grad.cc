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

#include <ATen/core/Reduction.h>
#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {

extern "C" int KLDivGrad(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                         void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  auto at_grad_output = tensors[0];
  auto at_input = tensors[1];
  auto at_target = tensors[2];
  auto at_output = tensors[nparam - 1];
  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);
  int64_t reduction = input_utils.GetIntInput(3);
  bool log_target = input_utils.GetBoolInput(4);

  int64_t at_reduction = reduction;
  if (reduction == 0) {
    at_reduction = at::Reduction::Sum;
  } else if (reduction == 1) {
    at_reduction = at::Reduction::Mean;
  } else if (reduction == 2) {
    at_reduction = at::Reduction::None;
  }

  at::Tensor grad_expanded = at_grad_output.expand_as(at_input);
  if (at_reduction == at::Reduction::Mean) {
    grad_expanded = grad_expanded / at_input.numel();
  }

  at::Tensor elem_grad;
  if (log_target) {
    elem_grad = -at_target.exp();
  } else {
    elem_grad = -at_target;
  }
  at_output.copy_(grad_expanded * elem_grad);
  return 0;
}

}  // namespace aten_op
}  // namespace op_plugin
