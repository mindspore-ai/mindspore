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
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <torch/extension.h>

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {
// Align with torch.logical_xor(input, other) -> Tensor[bool].
// MindSpore interface is defined in logical_xor_op.yaml; x/other are cast to bool by the framework.
// Call ATen logical_xor_out for element-wise logical XOR.
extern "C" int LogicalXor(int nparam, void **params, int *ndims, int64_t **shapes,
                          const char **dtypes, void *stream, void *extra) {
  // Tensor order: input, other, out.
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  auto at_input = tensors[0];
  auto at_other = tensors[1];
  auto at_output = tensors[2];

  at::logical_xor_out(at_output, at_input, at_other);
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
