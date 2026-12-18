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

extern "C" int RepeatInterleaveGrad(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes,
                                    void *stream, void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  auto at_input = tensors[0];
  auto at_repeats = tensors[1];
  auto at_output = tensors[nparam - 1];

  int64_t dim = input_utils.GetIntInput(2);
  auto indices = at::repeat_interleave(at_repeats);
  auto result_shape = at_input.sizes().vec();

  auto real_dim = dim < 0 ? dim + at_input.dim() : dim;
  result_shape[real_dim] = at_repeats.numel();

  auto result = at::zeros(result_shape, at_input.options());
  result.index_add_(dim, indices, at_input);

  EnsureOutputShapeInfo(input_info, 1);
  SetComputedOutputShape(input_info, 0, {result.sizes().begin(), result.sizes().end()});
  at_output.copy_(result);
  return 0;
}

REGISTER_COMPUTE_DEPEND_OP(RepeatInterleaveGrad)
}  // namespace aten_op
}  // namespace op_plugin
