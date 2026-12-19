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
#include <vector>

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {
extern "C" int CountNonZero(int nparam, void **params, int *ndims,
                   int64_t **shapes, const char **dtypes, void *stream,
                   void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes,
                                      dtypes, extra, c10::kCPU);
  auto at_input = tensors[0];
  auto at_output = tensors[nparam - 1];

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  if (!input_utils.IsNoneInput(1)) {
    std::vector<int64_t> dim_vec = input_utils.GetIntVecInput(1);
    at::IntArrayRef dim_array(dim_vec);
    at::count_nonzero_out(at_output, at_input, dim_array);
  } else {
    at::count_nonzero_out(at_output, at_input);
  }
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
