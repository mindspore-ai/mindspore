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
#include <ATen/ops/stft.h>
#include <torch/extension.h>

#include <optional>
#include <stdexcept>

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {
extern "C" int STFT(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                    void *extra) {
  constexpr int kExpectedParamCount = 9;  // Eight YAML inputs followed by output
  if (nparam != kExpectedParamCount) {
    throw std::runtime_error("STFT op plugin expects 8 inputs and 1 output, but got " + std::to_string(nparam) +
                             " parameters.");
  }

  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra);
  const auto &input = tensors[0];
  const auto &window = tensors[1];
  auto output = tensors[8];

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);
  const int64_t n_fft = input_utils.GetIntInput(2);
  const int64_t hop_length = input_utils.GetIntInput(3);
  const int64_t win_length = input_utils.GetIntInput(4);
  const bool normalized = input_utils.GetBoolInput(5);
  const bool onesided = input_utils.GetBoolInput(6);
  const bool return_complex = input_utils.GetBoolInput(7);

  // mindspore.ops.stft performs center padding before constructing the STFT
  // primitive, so use the non-centering ATen overload here.
  const auto result = at::stft(input, n_fft, std::optional<int64_t>(hop_length), std::optional<int64_t>(win_length),
                               std::optional<at::Tensor>(window), normalized, std::optional<bool>(onesided),
                               std::optional<bool>(return_complex), std::nullopt);
  output.copy_(result);
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
