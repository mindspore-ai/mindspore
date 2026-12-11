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
#include "utils/random_utils.h"

namespace op_plugin {
namespace aten_op {
extern "C" int InplaceNormal(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes,
                             void *stream, void *extra) {
  // Parameter list: [input, mean (scalar), std (scalar), seed, offset, output]
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  auto self = tensors[0];

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  constexpr size_t mean_idx = 1;
  constexpr size_t std_idx = 2;
  constexpr size_t seed_idx = 3;
  constexpr size_t offset_idx = 4;

  c10::Scalar mean_scalar = input_utils.GetScalarInput(mean_idx);
  c10::Scalar std_scalar = input_utils.GetScalarInput(std_idx);

  auto gen = MakeCPUGenerator(tensors[seed_idx], tensors[offset_idx]);

  double mean_value = mean_scalar.toDouble();
  double std_value = std_scalar.toDouble();

  (void)self.normal_(mean_value, std_value, gen);
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
