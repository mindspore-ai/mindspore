/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
extern "C" int SqrtGrad(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                        void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  auto &at_output = tensors[nparam - 1];
  auto &at_input1 = tensors[1];
  auto &at_input2 = tensors[0];
  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);
  if (at_input2.is_complex()) {
    auto conj_input2 = at_input2.conj();
    auto two = at::scalar_tensor(c10::complex<float>(2.0f, 0.0f), at_input2.options());
    at::div_out(at_output, at_input1, two * conj_input2);
  } else {
    auto two = at::scalar_tensor(2.0, at_input2.options());
    at::div_out(at_output, at_input1, two * at_input2);
  }
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
