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
#include <string>

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {
extern "C" int NewFull(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                        void *extra) {
  // Parameters: [self, size, fill_value, dtype(optional), output]
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  // self tensor is at index 0
  auto self = tensors[0];

  // Output tensor is at the last parameter position
  auto at_output = tensors[nparam - 1];

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  // Get size from second parameter (index 1)
  auto size = input_utils.GetIntVecInput(1);

  at::Scalar fill_value = input_utils.GetScalarInput(2);

  // Call ATen new_full_out API
  // Signature: at::new_full_out(out, self, size, fill_value)
  at::new_full_out(at_output, self, size, fill_value);

  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
