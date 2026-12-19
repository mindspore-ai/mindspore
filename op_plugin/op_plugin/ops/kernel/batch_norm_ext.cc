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
extern "C" int BatchNormExt(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                            void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  auto at_input = tensors[0];
  auto at_weight = tensors[1];
  auto at_bias = tensors[2];
  auto at_running_mean = tensors[3];
  auto at_running_var = tensors[4];
  auto at_output = tensors[nparam - 3];
  auto at_saved_mean = tensors[nparam - 2];
  auto at_saved_invstd = tensors[nparam - 1];

  bool training = input_utils.GetBoolInput(5);
  double momentum = input_utils.GetFloatInput(6);
  double eps = input_utils.GetFloatInput(7);

  /**
   * Use the high-level wrapper (aten::_batch_norm_impl_index) to match PyTorch semantics,
   * including correct handling of empty tensors (e.g. input.numel()==0).
   */
  auto result = at::_batch_norm_impl_index(
      at_input,
      at_weight,
      at_bias,
      at_running_mean,
      at_running_var,
      training,
      momentum,
      eps,
      /*cudnn_enabled=*/false);

  at_output.copy_(std::get<0>(result));
  /* Only when training */
  if (training) {
    at_saved_mean.copy_(std::get<1>(result));
    at_saved_invstd.copy_(std::get<2>(result));
  }

  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
