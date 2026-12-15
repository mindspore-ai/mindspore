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

#include <array>
#include <stdexcept>
#include <string>

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {

extern "C" int ConvolutionGrad(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes,
                               void *stream, void *extra) {
  // Parameter layout from yaml:
  // [dout, input, weight, bias, stride, padding, dilation, transposed, output_padding, groups, output_mask,
  //  dx, dw, dbias]
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  auto dout = tensors[0];
  auto input = tensors[1];
  auto weight = tensors[2];

  // Get bias sizes (optional)
  c10::optional<at::IntArrayRef> bias_sizes = c10::nullopt;
  if (!input_utils.IsNoneInput(3)) {
    auto bias = tensors[3];
    bias_sizes = bias.sizes();
  }

  auto stride = input_utils.GetIntVecInput(4);
  auto padding = input_utils.GetIntVecInput(5);
  auto dilation = input_utils.GetIntVecInput(6);
  bool transposed = input_utils.GetBoolInput(7);
  auto output_padding = input_utils.GetIntVecInput(8);
  int64_t groups = input_utils.GetIntInput(9);

  auto output_mask_vec = input_utils.GetIntVecInput(10);
  std::array<bool, 3> output_mask = {true, true, true};
  if (output_mask_vec.size() == 3) {
    output_mask[0] = output_mask_vec[0] != 0;
    output_mask[1] = output_mask_vec[1] != 0;
    output_mask[2] = output_mask_vec[2] != 0;
  } else if (output_mask_vec.size() != 0) {
    throw std::runtime_error("ConvolutionGrad: output_mask size must be 0 or 3, but got " +
                             std::to_string(output_mask_vec.size()) + ".");
  }

  // Output tensors
  auto dx = tensors[nparam - 3];
  auto dw = tensors[nparam - 2];
  auto dbias = tensors[nparam - 1];

  auto result = at::convolution_backward(dout, input, weight, bias_sizes, stride, padding, dilation, transposed,
                                         output_padding, groups, output_mask);

  if (output_mask[0]) {
    dx.copy_(std::get<0>(result));
  }
  if (output_mask[1]) {
    dw.copy_(std::get<1>(result));
  }
  if (output_mask[2] && bias_sizes.has_value()) {
    dbias.copy_(std::get<2>(result));
  }
  return 0;
}

}  // namespace aten_op
}  // namespace op_plugin
