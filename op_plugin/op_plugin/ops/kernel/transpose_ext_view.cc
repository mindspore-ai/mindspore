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

// Aligned with transpose_ext_view_op.yaml: args = (input, dim0, dim1), returns output (view semantics).
// Parameter list: [input, output]; dim0, dim1 from extra at index 0 and 1. ATen has no transpose_out, use copy_.
extern "C" int TransposeExtView(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes,
                                void *stream, void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  const at::Tensor &at_input = tensors[0];
  at::Tensor &at_output = tensors[nparam - 1];
  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);
  int64_t dim0 = input_utils.GetIntInput(0);
  int64_t dim1 = input_utils.GetIntInput(1);
  at_output.copy_(at_input.transpose(dim0, dim1));
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
