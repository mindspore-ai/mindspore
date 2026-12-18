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
#include <ATen/ops/quantile.h>
#include <torch/extension.h>
#include <array>
#include <optional>

#include "utils/op_utils.h"

namespace op_plugin::aten_op {
extern "C" int QuantileExt(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                           void *extra) {
  // Parameter layout: [input, q, dim, keepdim, interpolation, output].
  TORCH_CHECK(nparam == 6, "QuantileExt expects five inputs and one output");
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  auto &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);
  std::optional<int64_t> dim;
  if (!input_utils.IsNoneInput(2)) {
    dim = input_utils.GetIntInput(2);
  }
  const auto keepdim = input_utils.GetBoolInput(3);
  const auto interpolation = input_utils.GetIntInput(4);
  constexpr std::array<const char *, 5> methods = {"linear", "lower", "higher", "midpoint", "nearest"};
  TORCH_CHECK(interpolation >= 0 && interpolation < static_cast<int64_t>(methods.size()),
              "QuantileExt received an invalid interpolation mode");
  at::quantile_out(tensors.back(), tensors[0], tensors[1], dim, keepdim, methods[interpolation]);
  return 0;
}
}  // namespace op_plugin::aten_op
