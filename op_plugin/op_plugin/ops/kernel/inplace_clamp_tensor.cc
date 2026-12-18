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
extern "C" int InplaceClampTensor(int nparam, void **params, int *ndims,
                           int64_t **shapes, const char **dtypes, void *stream,
                           void *extra) {
  // Parameter list: [self, min (tensor|None), max (tensor|None), output]
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes,
                                      dtypes, extra, c10::kCPU);
  auto self = tensors[0];

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);
  c10::optional<at::Tensor> at_min = c10::nullopt;
  c10::optional<at::Tensor> at_max = c10::nullopt;
  if (!input_utils.IsNoneInput(1)) {
    at_min = tensors[1];
  }
  if (!input_utils.IsNoneInput(2)) {
    at_max = tensors[2];
  }

  self.clamp_(at_min, at_max);
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
