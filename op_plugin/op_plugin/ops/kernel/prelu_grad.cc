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
#include <vector>

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {

extern "C" int PReLUGrad(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                         void *extra) {
  // Parameter layout: [grad_output, input, weight, grad_input, grad_weight]
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  auto at_grad_output = tensors[0];
  auto at_input = tensors[1];
  auto at_weight = tensors[2];
  auto at_grad_input = tensors[3];
  auto at_grad_weight = tensors[4];

  // Call ATen backward interface
  auto result = at::_prelu_kernel_backward(at_grad_output, at_input, at_weight);
  auto grad_input = std::get<0>(result);
  auto grad_weight = std::get<1>(result);

  // _prelu_kernel_backward returns per-element grad_weight contribution.
  // Reduce it to the real weight shape before copy.
  if (grad_weight.sizes() != at_grad_weight.sizes()) {
    if (at_grad_weight.numel() == 1) {
      grad_weight = grad_weight.sum();
    } else {
      const int64_t channel_dim = at_input.dim() > 1 ? 1 : 0;
      std::vector<int64_t> reduce_dims;
      reduce_dims.reserve(static_cast<size_t>(grad_weight.dim()));
      for (int64_t dim = 0; dim < grad_weight.dim(); ++dim) {
        if (dim != channel_dim) {
          reduce_dims.push_back(dim);
        }
      }
      if (!reduce_dims.empty()) {
        grad_weight = at::sum(grad_weight, reduce_dims);
      }
      grad_weight = grad_weight.reshape(at_grad_weight.sizes());
    }
  }
  if (grad_input.sizes() != at_grad_input.sizes()) {
    grad_input = grad_input.reshape(at_grad_input.sizes());
  }

  // Copy results to output tensors
  at_grad_input.copy_(grad_input);
  at_grad_weight.copy_(grad_weight);

  return 0;
}

}  // namespace aten_op
}  // namespace op_plugin
