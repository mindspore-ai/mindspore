/**
 * Copyright 2025 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <torch/extension.h>
#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {
extern "C" int Atan2(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                       void *extra) {
  // Convert input parameters to ATen tensors
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  // Parse input tensors and output tensor (input: 0, other: 1, output: 2)
  auto input = tensors[0];
  auto other = tensors[1];
  auto output = tensors[2];

  // Call PyTorch's atan2_out to perform calculation and write to output
  at::atan2_out(output, input, other);
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
