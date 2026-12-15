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
#include "utils/random_utils.h"

namespace op_plugin {
namespace aten_op {
extern "C" int InplaceBernoulliScalar(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes,
                                      void *stream, void *extra) {
  // Parameter list: [input, p (scalar), seed, offset, output]
  // For inplace operation, output is the same as input
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  auto self = tensors[0];
  auto out = tensors[nparam - 1];

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);
  auto p_scalar = input_utils.GetScalarInput(1);

  constexpr size_t seed_idx = 2;
  constexpr size_t offset_idx = 3;
  auto gen = MakeCPUGenerator(tensors[seed_idx], tensors[offset_idx]);

  at::bernoulli_out(out, self, p_scalar.toDouble(), gen);
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
