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
extern "C" int NanToNum(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                        void *extra) {
  // Parameter list: [input, nan, posinf, neginf, output]
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  auto at_input = tensors[0];
  auto at_output = tensors[nparam - 1];

  // Extract optional scalar parameters
  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  // nan parameter at index 1
  c10::optional<double> nan_opt = c10::nullopt;
  if (!input_utils.IsNoneInput(1)) {
    nan_opt = input_utils.GetFloatInput(1);
  }

  // posinf parameter at index 2
  c10::optional<double> posinf_opt = c10::nullopt;
  if (!input_utils.IsNoneInput(2)) {
    posinf_opt = input_utils.GetFloatInput(2);
  }

  // neginf parameter at index 3
  c10::optional<double> neginf_opt = c10::nullopt;
  if (!input_utils.IsNoneInput(3)) {
    neginf_opt = input_utils.GetFloatInput(3);
  }


  at::nan_to_num_out(at_output, at_input, nan_opt, posinf_opt, neginf_opt);

  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
