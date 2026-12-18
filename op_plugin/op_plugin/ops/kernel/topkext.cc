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
extern "C" int TopkExt(int nparam, void **params, int *ndims,
                       int64_t **shapes, const char **dtypes, void *stream,
                       void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes,
                                      dtypes, extra, c10::kCPU);
  auto at_input = tensors[0];
  auto at_values = tensors[nparam - 2];
  auto at_indices = tensors[nparam - 1];

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  // Get k parameter (int), required
  auto k = input_utils.GetIntInput(1);

  // Get dim parameter (int), default is -1
  auto dim = -1;
  if (!input_utils.IsNoneInput(2)) {
    dim = input_utils.GetIntInput(2);
  }

  // Get largest parameter (bool), default is true
  auto largest = true;
  if (!input_utils.IsNoneInput(3)) {
    largest = input_utils.GetBoolInput(3);
  }

  // Get sorted parameter (bool), default is true
  auto sorted = true;
  if (!input_utils.IsNoneInput(4)) {
    sorted = input_utils.GetBoolInput(4);
  }
  at::topk_out(at_values, at_indices, at_input, k, dim, largest, sorted);

  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
