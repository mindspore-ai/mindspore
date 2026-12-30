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
extern "C" int RandInt(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                       void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  int64_t low = tensors[0].item<int64_t>();
  int64_t high = tensors[1].item<int64_t>();

  auto shape_tensor = tensors[2].contiguous();
  c10::IntArrayRef shape(shape_tensor.data_ptr<int64_t>(), shape_tensor.numel());

  auto *gen = input_utils.GetGeneratorInput(3);
  auto at_output = tensors[nparam - 1];

  at::randint_out(at_output, low, high, shape, *gen);
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
