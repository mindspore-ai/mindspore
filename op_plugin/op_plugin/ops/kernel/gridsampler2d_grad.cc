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
extern "C" int GridSampler2DGrad(int nparam, void **params, int *ndims,
                   int64_t **shapes, const char **dtypes, void *stream,
                   void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes,
                                      dtypes, extra, c10::kCPU);
  auto at_grad = tensors[0];
  auto at_input = tensors[1];
  auto at_grid = tensors[2];
  auto at_dx = tensors[nparam - 2];
  auto at_dgrid = tensors[nparam - 1];
  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  auto at_mode = input_utils.GetIntInput(3);
  auto at_padding_mode = input_utils.GetIntInput(4);
  auto at_align_corners = input_utils.GetBoolInput(5);
  auto at_output_mask = input_utils.GetIntVecInput(6);
  if (at_output_mask.size() != 2) {
    throw std::invalid_argument("output_mask size must be 2");
  }
  std::array<bool, 2> output_mask = {
    static_cast<bool>(at_output_mask[0]),
    static_cast<bool>(at_output_mask[1])
  };

  at::grid_sampler_2d_backward_out(at_dx, at_dgrid, at_grad, at_input, at_grid,
                at_mode, at_padding_mode, at_align_corners, output_mask);

  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
