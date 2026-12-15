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

extern "C" int Embedding(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                         void *extra) {
  // Parameter layout: [input(indices), weight, padding_idx, max_norm, norm_type, scale_grad_by_freq, output]
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  auto indices = tensors[0];
  auto weight = tensors[1];
  int64_t padding_idx = -1;
  double max_norm = 0.0;
  double norm_type = 2.0;
  bool scale_grad_by_freq = false;
  if (!input_utils.IsNoneInput(2)) {
    padding_idx = input_utils.GetIntInput(2);
  }
  if (!input_utils.IsNoneInput(3)) {
    max_norm = input_utils.GetFloatInput(3);
  }
  if (!input_utils.IsNoneInput(4)) {
    norm_type = input_utils.GetFloatInput(4);
  }
  if (!input_utils.IsNoneInput(5)) {
    scale_grad_by_freq = input_utils.GetBoolInput(5);
  }
  auto output = tensors[nparam - 1];

  // Handle max_norm if specified (max_norm > 0 means it's set)
  if (max_norm > 0) {
    at::embedding_renorm_(weight, indices, max_norm, norm_type);
  }

  // Call ATen embedding_out: write result directly to output (sparse=false for CPU)
  at::embedding_out(output, weight, indices, padding_idx, scale_grad_by_freq, false);

  return 0;
}

}  // namespace aten_op
}  // namespace op_plugin
