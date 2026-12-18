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

extern "C" int NLLLoss2d(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                         void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  auto at_input = tensors[0];
  auto at_target = tensors[1];

  c10::optional<at::Tensor> at_weight = c10::nullopt;
  if (!input_utils.IsNoneInput(2)) {
    at_weight = tensors[2];
  }

  int64_t ms_reduction = input_utils.GetIntInput(3);
  int64_t ignore_index = input_utils.GetIntInput(4);

  auto at_loss_out = tensors[nparam - 2];
  auto at_total_weight_out = tensors[nparam - 1];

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

  // Use _out version: nll_loss2d_forward_out(output, total_weight, self, target, weight, reduction, ignore_index)
  auto at_target_int64 = at_target.to(torch::kInt64);
  at::nll_loss2d_forward_out(
    at_loss_out, at_total_weight_out, at_input, at_target_int64, at_weight, reduction, ignore_index);
  if (reduction == 0) {
    at_loss_out.masked_fill_(at_target_int64.eq(ignore_index), 0);
  }

  return 0;
}

}  // namespace aten_op
}  // namespace op_plugin
