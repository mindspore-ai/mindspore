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
extern "C" int ArgSort(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                       void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  // Get input tensor (index 0)
  auto input = tensors[0];

  // Get optional parameters with defaults
  auto dim_opt = input_utils.GetOptionalIntInput(1);
  int64_t dim = dim_opt.has_value() ? dim_opt.value() : -1;

  auto descending_opt = input_utils.GetOptionalBoolInput(2);
  bool descending = descending_opt.has_value() ? descending_opt.value() : false;

  auto stable_opt = input_utils.GetOptionalBoolInput(3);
  bool stable = stable_opt.has_value() ? stable_opt.value() : false;

  // Get output tensor (last tensor)
  auto output = tensors[nparam - 1];

  // Call torch argsort_out function
  at::argsort_out(output, input, stable, dim, descending);
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
