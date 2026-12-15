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
#include <iostream>

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {
extern "C" int MatMul(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                      void *extra) {
  // Parameter list: [input, mat2, transpose_a, transpose_b, output]; transpose_* at index 2 and 3
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);
  bool transpose_a = input_utils.GetBoolInput(2);
  bool transpose_b = input_utils.GetBoolInput(3);

  auto at_input = tensors[0];
  auto at_mat2 = tensors[1];
  auto at_output = tensors[nparam - 1];

  at::Tensor a = transpose_a ? at_input.t() : at_input;
  at::Tensor b = transpose_b ? at_mat2.t() : at_mat2;
  at::mm_out(at_output, a, b);
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
