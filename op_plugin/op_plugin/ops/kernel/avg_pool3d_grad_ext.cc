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
#include <vector>

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {
extern "C" int AvgPool3DGradExt(int nparam, void **params, int *ndims, int64_t **shapes,
                              const char **dtypes, void *stream, void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  auto at_input0 = tensors[0];
  auto at_input1 = tensors[1];
  auto at_output = tensors[nparam - 1];

  auto kernel_size = input_utils.GetIntVecInput(2);

  std::vector<int64_t> stride_vec;
  at::IntArrayRef stride = at::IntArrayRef{};
  if (!input_utils.IsNoneInput(3)) {
    stride_vec = input_utils.GetIntVecInput(3);
    stride = stride_vec;
  }

  std::vector<int64_t> padding = input_utils.GetIntVecInput(4);
  bool ceil_mode = input_utils.GetBoolInput(5);
  bool count_include_pad = input_utils.GetBoolInput(6);

  c10::optional<int64_t> divisor_override = c10::nullopt;
  if (!input_utils.IsNoneInput(7)) {
    divisor_override = input_utils.GetIntInput(7);
  }

  at::avg_pool3d_backward_out(at_output, at_input0, at_input1, kernel_size, stride,
                              padding, ceil_mode, count_include_pad, divisor_override);

  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
