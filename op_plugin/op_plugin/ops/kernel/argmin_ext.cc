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
extern "C" int ArgMinExt(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                         void *extra) {
  // Convert parameters to ATen tensors
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  // Get input and output tensors
  auto at_input = tensors[0];
  auto at_output = tensors[nparam - 1];
  // Extract kernel input information
  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);
  // Get keepdim parameter
  bool keepdim = input_utils.GetBoolInput(2);
  // Get dim parameter (could be None)
  if (input_utils.IsNoneInput(1)) {
    // Call argmin without dim specified
    at::argmin_out(at_output, at_input, c10::nullopt, keepdim);
  } else {
    // Call argmin with dim specified
    int64_t dim = input_utils.GetIntInput(1);
    at::argmin_out(at_output, at_input, dim, keepdim);
  }
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
