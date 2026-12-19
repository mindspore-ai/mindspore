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
extern "C" int SoftmaxBackward(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes,
                               void *stream, void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  auto grad_output = tensors[0];   // dout
  auto output = tensors[1];       // out (forward softmax result)
  auto grad_input = tensors[nparam - 1];
  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);
  // args: dout(0), out(1), dim(2) per softmax_backward_op.yaml
  int64_t dim = input_utils.GetIntInput(2);
  at::ScalarType input_dtype = grad_output.scalar_type();
  at::_softmax_backward_data_out(grad_input, grad_output, output, dim, input_dtype);
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
