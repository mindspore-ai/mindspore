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
#include <vector>
#include <array>
#include <tuple>

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {
extern "C" int LayerNormGradExt(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes,
                                void *stream, void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  auto dy = tensors[0];
  auto input = tensors[1];
  auto normalized_shape = input_utils.GetIntVecInput(2);
  auto mean = tensors[3];
  auto rstd = tensors[4];

  c10::optional<at::Tensor> weight = c10::nullopt;
  bool has_weight = !input_utils.IsNoneInput(5);
  if (has_weight) {
    weight = tensors[5];
  }

  c10::optional<at::Tensor> bias = c10::nullopt;
  bool has_bias = !input_utils.IsNoneInput(6);
  if (has_bias) {
    bias = tensors[6];
  }

  std::array<bool, 3> output_mask = {true, true, true};
  auto output_mask_vec = input_utils.GetIntVecInput(7);
  if (output_mask_vec.size() == 3) {
      output_mask[0] = output_mask_vec[0] != 0;
      output_mask[1] = output_mask_vec[1] != 0;
      output_mask[2] = output_mask_vec[2] != 0;
  }
  auto result = at::native_layer_norm_backward(dy, input, normalized_shape, mean, rstd, weight, bias, output_mask);

  if (output_mask[0]) {
      auto d_input = tensors[8];
      d_input.copy_(std::get<0>(result));
  }

  if (output_mask[1] && has_weight) {
      auto d_weight = tensors[9];
      d_weight.copy_(std::get<1>(result));
  }

  if (output_mask[2] && has_bias) {
      auto d_bias = tensors[10];
      d_bias.copy_(std::get<2>(result));
  }

  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
