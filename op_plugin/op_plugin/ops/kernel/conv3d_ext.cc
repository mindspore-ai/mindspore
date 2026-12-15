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

extern "C" int Conv3DExt(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                         void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  auto at_input = tensors[0];
  auto at_weight = tensors[1];
  auto at_output = tensors[nparam - 1];

  c10::optional<at::Tensor> at_bias = c10::nullopt;
  if (!input_utils.IsNoneInput(2)) {
    at_bias = tensors[2];
  }

  auto stride = input_utils.GetIntVecInput(3);
  auto padding = input_utils.GetIntVecInput(4);
  auto dilation = input_utils.GetIntVecInput(5);
  int64_t groups = input_utils.GetIntInput(6);

  // convolution_out: out, input, weight, bias, stride, padding, dilation, transposed, output_padding, groups
  // For 3D convolution, output_padding should be 3 elements (D, H, W)
  std::vector<int64_t> output_padding = {0, 0, 0};
  at::convolution_out(at_output, at_input, at_weight, at_bias, stride, padding, dilation, false, output_padding,
                      groups);
  return 0;
}

}  // namespace aten_op
}  // namespace op_plugin
