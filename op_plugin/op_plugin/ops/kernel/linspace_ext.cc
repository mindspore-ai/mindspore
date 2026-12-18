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
#include <string.h>
#include <torch/extension.h>
#include <iostream>

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {
extern "C" int LinSpaceExt(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                           void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  constexpr size_t start_idx = 0;
  constexpr size_t end_idx = 1;
  constexpr size_t steps_idx = 2;

  at::Scalar start = input_utils.GetScalarInput(start_idx);
  at::Scalar end = input_utils.GetScalarInput(end_idx);
  int64_t steps = input_utils.GetIntInput(steps_idx);

  auto output = tensors[nparam - 1];

  at::linspace_out(output, start, end, steps);
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
