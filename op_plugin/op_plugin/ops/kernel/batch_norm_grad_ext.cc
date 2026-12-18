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
#include <array>

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {
extern "C" int BatchNormGradExt(int nparam, void **params, int *ndims,
                               int64_t **shapes, const char **dtypes,
                               void *stream, void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  auto at_grad_out = tensors[0];
  auto at_input = tensors[1];
  auto at_weight = tensors[2];
  auto at_running_mean = tensors[3];
  auto at_running_var = tensors[4];
  auto at_saved_mean = tensors[5];
  auto at_saved_rstd = tensors[6];
  auto at_grad_input = tensors[nparam - 3];
  auto at_grad_weight = tensors[nparam - 2];
  auto at_grad_bias = tensors[nparam - 1];

  bool training = input_utils.GetBoolInput(7);
  double eps = input_utils.GetFloatInput(8);
  auto output_mask = input_utils.GetIntVecInput(9);

  /* Convert output_mask to std::array<bool, 3> */
  std::array<bool, 3> mask = {output_mask[0] != 0, output_mask[1] != 0, output_mask[2] != 0};

  /**
   * Use the high-level backward (aten::_batch_norm_impl_index_backward) to match PyTorch semantics,
   * including correct handling of empty tensors and backend selection compatibility.
   * CPU backend index is 0 (Native); reservedSpace is an empty byte tensor on CPU.
   */
  const int64_t impl_index = 0;
  at::Tensor reserved_space = at::empty({0}, at_input.options().dtype(at::kByte));

  auto grads = at::_batch_norm_impl_index_backward(
      impl_index,
      at_input,
      at_grad_out,
      at_weight,
      at_running_mean,
      at_running_var,
      at_saved_mean,
      at_saved_rstd,
      training,
      eps,
      mask,
      reserved_space);

  if (mask[0]) {
    at_grad_input.copy_(std::get<0>(grads));
  }
  if (mask[1]) {
    at_grad_weight.copy_(std::get<1>(grads));
  }
  if (mask[2]) {
    at_grad_bias.copy_(std::get<2>(grads));
  }

  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
