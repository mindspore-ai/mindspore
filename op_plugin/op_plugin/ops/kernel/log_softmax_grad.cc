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

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {

extern "C" int LogSoftmaxGrad(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes,
                              void *stream, void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  // Parameter list: [logits, grad, axis, output]
  auto at_logits = tensors[0];  // output from forward pass (log_softmax output)
  auto at_grad = tensors[1];    // gradient from upstream
  int64_t axis = input_utils.GetIntInput(2);
  auto at_output = tensors[nparam - 1];

  // Get the dtype of the input logits
  at::ScalarType input_dtype = at_logits.scalar_type();

  // Use out interface directly to avoid extra copy
  at::_log_softmax_backward_data_out(at_output, at_grad, at_logits, axis, input_dtype);

  return 0;
}

}  // namespace aten_op
}  // namespace op_plugin
