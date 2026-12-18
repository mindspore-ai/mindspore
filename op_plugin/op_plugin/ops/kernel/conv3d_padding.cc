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
namespace {
constexpr int64_t kPaddingValid = 0;
constexpr int64_t kPaddingSame = 1;
}  // namespace

extern "C" int Conv3DPadding(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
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
  int64_t padding_mode = input_utils.GetIntInput(4);
  auto dilation = input_utils.GetIntVecInput(5);
  int64_t groups = input_utils.GetIntInput(6);

  if (padding_mode != kPaddingValid && padding_mode != kPaddingSame) {
    throw std::runtime_error("Conv3DPadding: unsupported padding mode " + std::to_string(padding_mode) +
                             ", expected 0 (valid) or 1 (same).");
  }
  c10::string_view padding = (padding_mode == kPaddingSame) ? "same" : "valid";
  auto result = at::conv3d(at_input, at_weight, at_bias, stride, padding, dilation, groups);
  at_output.copy_(result);
  return 0;
}

}  // namespace aten_op
}  // namespace op_plugin
