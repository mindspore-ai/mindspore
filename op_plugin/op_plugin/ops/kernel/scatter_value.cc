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

extern "C" int ScatterValue(int nparam, void **params, int *ndims, int64_t **shapes,
                            const char **dtypes, void *stream, void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  auto at_input = tensors[0];
  auto at_index = tensors[2];
  auto at_output = tensors[nparam - 1];

  auto dim = input_utils.GetIntInput(1);
  auto value = input_utils.GetScalarInput(3);

  // reduce: 0 or None = "none", 1 = "add", 2 = "multiply"
  if (!input_utils.IsNoneInput(4)) {
    auto reduce = input_utils.GetIntInput(4);
    if (reduce == 1) {
      at::scatter_out(at_output, at_input, dim, at_index, value, "add");
    } else if (reduce == 2) {
      at::scatter_out(at_output, at_input, dim, at_index, value, "multiply");
    } else {
      // reduce == 0 or other: no reduce
      at::scatter_out(at_output, at_input, dim, at_index, value);
    }
  } else {
    at::scatter_out(at_output, at_input, dim, at_index, value);
  }

  return 0;
}

}  // namespace aten_op
}  // namespace op_plugin
