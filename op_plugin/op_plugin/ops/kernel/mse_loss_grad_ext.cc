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
#include <string.h>
#include <torch/extension.h>
#include <ATen/ExpandUtils.h>
#include <iostream>

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {
extern "C" int MSELossGradExt(int nparam, void **params, int *ndims, int64_t **shapes,
                              const char **dtypes, void *stream, void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  auto dout = tensors[0];
  auto x = tensors[1];
  auto target = tensors[2];
  auto dx = tensors[nparam - 1];

  KernelInputInfo& input_info = *static_cast<KernelInputInfo*>(extra);
  KernelInputUtils input_utils(input_info);
  int64_t ms_reduction = input_utils.GetIntInput(3);

  int64_t pt_reduction;
  switch (ms_reduction) {
    case 0:
      pt_reduction = at::Reduction::Sum;
      break;
    case 1:
      pt_reduction = at::Reduction::Mean;
      break;
    case 2:
      pt_reduction = at::Reduction::None;
      break;
    default:
      pt_reduction = at::Reduction::Mean;
  }

  std::vector<at::Tensor> broadcasted = at::broadcast_tensors({x, target});
  at::Tensor x_expand = broadcasted[0];
  at::Tensor target_expand = broadcasted[1];

  at::Tensor grad = at::mse_loss_backward(dout, x_expand, target_expand, pt_reduction);

  if (grad.sizes() != dx.sizes()) {
    grad = at::sum_to(grad, dx.sizes());
  }

  dx.copy_(grad);
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
