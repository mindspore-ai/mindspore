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
extern "C" int UpsampleBilinear2DGrad(int nparam, void **params, int *ndims, int64_t **shapes,
                                      const char **dtypes, void *stream, void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  KernelInputInfo& input_info = *static_cast<KernelInputInfo*>(extra);
  KernelInputUtils input_utils(input_info);

  auto at_grad_output = tensors[0];
  auto at_grad_input = tensors[nparam - 1];

  auto input_size = input_utils.GetIntVecInput(1);

  c10::optional<double> scales_h = c10::nullopt;
  c10::optional<double> scales_w = c10::nullopt;
  if (!input_utils.IsNoneInput(3)) {
    auto scales_vec = input_utils.GetFloatVecInput(3);
    scales_h = static_cast<double>(scales_vec[0]);
    scales_w = static_cast<double>(scales_vec[1]);
  }

  bool align_corners = input_utils.GetBoolInput(4);
  if (input_utils.IsNoneInput(2)) {
    at::upsample_bilinear2d_backward_out(at_grad_input, at_grad_output, at::IntArrayRef(),
                                          input_size, align_corners, scales_h, scales_w);
  } else {
    auto output_size = input_utils.GetIntVecInput(2);
    at::upsample_bilinear2d_backward_out(at_grad_input, at_grad_output, output_size,
                                          input_size, align_corners, scales_h, scales_w);
  }

  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
