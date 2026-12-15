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
#include <iostream>

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {
extern "C" int BinaryCrossEntropy(int nparam, void **params, int *ndims,
                                  int64_t **shapes, const char **dtypes,
                                  void *stream, void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  auto input = tensors[0];
  auto target = tensors[1];
  auto out = tensors[nparam - 1];

  c10::optional<at::Tensor> weight = c10::nullopt;
  if (!input_utils.IsNoneInput(2)) {
    weight = tensors[2];
  }

  auto reduction = input_utils.GetIntInput(3);

  at::Tensor tmp_out;

  switch (reduction) {
    case 0:  /* MS REDUCTION_SUM */
      reduction = at::Reduction::Sum;
      tmp_out = at::binary_cross_entropy(input, target, weight, reduction);
      out.copy_(tmp_out);
      break;
    case 1:  /* MS MEAN */
      reduction = at::Reduction::Mean;
      tmp_out = at::binary_cross_entropy(input, target, weight, reduction);
      out.copy_(tmp_out);
      break;
    case 2:  /* MS NONE */
      reduction = at::Reduction::None;
      at::binary_cross_entropy_out(out, input, target, weight, reduction);
      break;
    default:
      TORCH_CHECK(false, "BinaryCrossEntropy: unsupported MindSpore reduction value: ", reduction);
  }

  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
