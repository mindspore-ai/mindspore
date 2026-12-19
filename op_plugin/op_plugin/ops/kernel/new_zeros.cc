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
extern "C" int NewZeros(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                         void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  // Parameters: [input_tensor, size, dtype(optional), output_tensor]
  auto input_tensor = tensors[0];
  auto at_output = tensors[nparam - 1];  // Last parameter is the output tensor

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  // Get the size from second parameter
  auto size = input_utils.GetIntVecInput(1);

  // Call ATen new_zeros_out API: new_zeros_out(out, self, size)
  // Fills output with zeros, matching self's shape/dtype/layout
  at::new_zeros_out(at_output, input_tensor, size);

  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
