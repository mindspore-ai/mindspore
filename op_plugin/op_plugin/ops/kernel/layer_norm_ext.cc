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
extern "C" int LayerNormExt(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                            void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  auto at_input = tensors[0];
  auto at_normalized_shape = input_utils.GetIntVecInput(1);
  c10::optional<at::Tensor> at_weight = c10::nullopt;
  if (!input_utils.IsNoneInput(2)) {
    at_weight = tensors[2];
  }
  c10::optional<at::Tensor> at_bias = c10::nullopt;
  if (!input_utils.IsNoneInput(3)) {
    at_bias = tensors[3];
  }
  auto eps = input_utils.GetFloatInput(4);
  auto at_output_x = tensors[5];
  auto at_mean = tensors[6];
  auto at_rstd = tensors[7];

  at::native_layer_norm_out(at_output_x, at_mean, at_rstd, at_input,
                          at::IntArrayRef(at_normalized_shape),
                          at_weight, at_bias, eps);

  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
