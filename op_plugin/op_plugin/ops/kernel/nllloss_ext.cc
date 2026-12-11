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
 * distributed the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <torch/extension.h>

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {

extern "C" int NLLLossExt(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes,
                          void *stream, void *extra) {
  // Parameter list: [logits, labels, weight, reduction, ignore_index, loss, total_weight]
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  auto at_logits = tensors[0];
  auto at_labels = tensors[1];
  auto at_labels_int64 = at_labels.to(torch::kInt64);

  // weight parameter at index 2 (optional tensor)
  c10::optional<at::Tensor> at_weight = c10::nullopt;
  if (!input_utils.IsNoneInput(2)) {
    at_weight = tensors[2];
  }

  // reduction parameter at index 3 (int)
  int64_t ms_reduction = input_utils.GetIntInput(3);

  // ignore_index parameter at index 4 (int)
  int64_t ignore_index = input_utils.GetIntInput(4);

  // Output tensors
  auto at_loss_out = tensors[nparam - 2];
  auto at_total_weight_out = tensors[nparam - 1];

  // Convert MindSpore reduction enum to PyTorch enum
  // MindSpore: 0=sum, 1=mean, 2=none
  // PyTorch:   0=none, 1=mean, 2=sum
  int64_t pt_reduction;
  if (ms_reduction == 0) {
    pt_reduction = 2;
  } else if (ms_reduction == 1) {
    pt_reduction = 1;
  } else {
    pt_reduction = 0;
  }

  at::nll_loss_out(at_loss_out, at_logits, at_labels_int64, at_weight, pt_reduction, ignore_index);
  if (pt_reduction == 0) {
    at_loss_out.masked_fill_(at_labels_int64.eq(ignore_index), 0);
  }

  // Compute total_weight: sum of weights for valid (non-ignored) targets.
  auto valid_mask = at_labels_int64.ne(ignore_index);
  if (at_weight.has_value()) {
    auto valid_labels = at_labels_int64.masked_select(valid_mask);
    if (valid_labels.numel() == 0) {
      at_total_weight_out.zero_();
    } else {
      at_total_weight_out.copy_(at_weight.value().index({valid_labels}).sum());
    }
  } else {
    at_total_weight_out.copy_(valid_mask.sum().to(at_logits.dtype()));
  }

  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
