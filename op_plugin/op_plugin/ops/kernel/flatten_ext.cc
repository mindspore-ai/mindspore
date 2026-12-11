/**
 * Copyright MindSpore Authors.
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
extern "C" int FlattenExt(int nparam, void **params, int *ndims, int64_t **shapes,
                          const char **dtypes, void *stream, void *extra) {
  auto tensors = ConvertToATenTensors(
      nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  int start_dim = input_utils.GetIntInput(1);
  int end_dim = input_utils.GetIntInput(2);

  const at::Tensor &at_input = tensors[0];
  at::Tensor &at_output = tensors[3];

  at::Tensor flatten_result = at::flatten(at_input, start_dim, end_dim);
  at_output.copy_(flatten_result);

  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
