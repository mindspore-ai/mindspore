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
#include <iostream>
#include <vector>
#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {

extern "C" int ReduceAll(int nparam, void **params, int *ndims, int64_t **shapes,
                         const char **dtypes, void *stream, void *extra) {
    auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
    auto at_input = tensors[0];
    auto at_output = tensors[nparam - 1];
    KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
    KernelInputUtils input_utils(input_info);
    if (!input_utils.IsNoneInput(1) && !input_utils.IsNoneInput(2)) {
        std::vector<int64_t> dim_vec = input_utils.GetIntVecInput(1);
        bool keepdim = input_utils.GetBoolInput(2);
        if (dim_vec.size() > 1) {
          throw std::runtime_error(
              "ReduceAll operator requires the input dimension tuple to have exactly one element, "
              "but got " + std::to_string(dim_vec.size()));
      }
      if (!dim_vec.empty()) {
        int64_t dim = dim_vec[0];
        at::all_out(at_output, at_input, dim, keepdim);
      } else {
        at::all_out(at_output, at_input);
      }
    } else {
        at::all_out(at_output, at_input);
    }
    return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
