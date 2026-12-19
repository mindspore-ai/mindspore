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
#include "utils/random_utils.h"

namespace op_plugin {
namespace aten_op {
extern "C" int UniformExt(int nparam, void **params, int *ndims,
                          int64_t **shapes, const char **dtypes, void *stream,
                          void *extra) {
  // Parameter list according to YAML: [tensor, a, b, seed, offset, output]
  // tensor(0), a(1-scalar), b(2-scalar), seed(3), offset(4), output(nparam-1)
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes,
                                      dtypes, extra, c10::kCPU);
  auto at_output = tensors[nparam - 1];
  auto at_seed = tensors[3];
  auto at_offset = tensors[4];

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  auto from_num = input_utils.GetFloatInput(1);
  auto to_num = input_utils.GetFloatInput(2);

  // Get seed and offset tensors to create generator
  auto gen = MakeCPUGenerator(at_seed, at_offset);
  at_output.uniform_(from_num, to_num, gen);

  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
