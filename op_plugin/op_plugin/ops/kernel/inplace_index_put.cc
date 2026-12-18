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

namespace op_plugin {
namespace aten_op {
extern "C" int InplaceIndexPut(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes,
                                  void *stream, void *extra) {
  // Parameter list: [input, indices(tuple of tensors), values, accumulate]
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  auto self = tensors[0];

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  // Get indices as a tuple of tensors
  // indices starts at parameter index 1, and count is determined by nparam - 3 (input, values, accumulate)
  // We need to determine how many index tensors there are
  int num_indices = nparam - 4;  // total params - input - values - accumulate - output
  c10::List<c10::optional<at::Tensor>> indices;
  for (int i = 0; i < num_indices; i++) {
    auto index_tensor = tensors[1 + i];
    if (index_tensor.defined() && index_tensor.numel() >= 0) {
      indices.push_back(index_tensor);
    } else {
      indices.push_back(c10::nullopt);
    }
  }

  auto values = tensors[nparam - 3];
  bool accumulate = input_utils.GetBoolInput(nparam - 2);

  self.index_put_(indices, values, accumulate);
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
