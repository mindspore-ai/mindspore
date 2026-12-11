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
extern "C" int BernoulliExt(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes,
                            void *stream, void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  auto at_input = tensors[0];
  constexpr size_t seed_idx = 1;
  constexpr size_t offset_idx = 2;
  auto at_output = tensors[nparam - 1];
  auto gen = MakeCPUGenerator(tensors[seed_idx], tensors[offset_idx]);
  at::bernoulli_out(at_output, at_input, gen);
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
