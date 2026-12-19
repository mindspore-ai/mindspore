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
extern "C" int TanhGrad(int nparam, void **params, int *ndims, int64_t **shapes,
                       const char **dtypes, void *stream, void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes,
                                     extra, c10::kCPU);
  // MindSpore tanh_grad(y, dy) -> dx; ATen tanh_backward_out(grad_input, grad_output, output)
  auto y = tensors[0];
  auto dy = tensors[1];
  auto grad_input = tensors[nparam - 1];
  at::tanh_backward_out(grad_input, dy, y);
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
