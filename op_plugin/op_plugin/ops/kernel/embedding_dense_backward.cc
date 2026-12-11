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

extern "C" int EmbeddingDenseBackward(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes,
                                      void *stream, void *extra) {
  // Parameter layout: [grad, indices, num_weights, padding_idx, scale_grad_by_freq, output]
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  auto grad = tensors[0];
  auto indices = tensors[1];
  int64_t num_weights = input_utils.GetIntInput(2);
  int64_t padding_idx = -1;
  bool scale_grad_by_freq = false;
  if (!input_utils.IsNoneInput(3)) {
    padding_idx = input_utils.GetIntInput(3);
  }
  if (!input_utils.IsNoneInput(4)) {
    scale_grad_by_freq = input_utils.GetBoolInput(4);
  }
  auto output = tensors[nparam - 1];

  // Call ATen embedding_dense_backward function
  auto result = at::embedding_dense_backward(grad, indices, num_weights, padding_idx, scale_grad_by_freq);
  output.copy_(result);

  return 0;
}

}  // namespace aten_op
}  // namespace op_plugin
