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
extern "C" int Baddbmm(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                       void *extra) {
  // Parameter list: [input, batch1, batch2, beta, alpha, output]
  // Convert input parameters to ATen tensors for compatibility with PyTorch's C++ API
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  auto at_input = tensors[0];   // First parameter: input tensor
  auto at_batch1 = tensors[1];  // Second parameter: batch1 tensor
  auto at_batch2 = tensors[2];  // Third parameter: batch2 tensor
  auto at_beta = input_utils.GetScalarInput(3);    // Fourth parameter: beta scalar
  auto at_alpha = input_utils.GetScalarInput(4);   // Fifth parameter: alpha scalar
  auto at_output = tensors[5];  // Sixth parameter: output tensor (result)

  // Call ATen interface to perform the baddbmm operation: output = beta * input + alpha * (batch1 @ batch2)
  at::baddbmm_out(at_output, at_input, at_batch1, at_batch2, at_beta, at_alpha);

  return 0;  // Return success status
}
}  // namespace aten_op
}  // namespace op_plugin
