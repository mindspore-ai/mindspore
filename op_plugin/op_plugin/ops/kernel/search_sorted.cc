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

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {

extern "C" int SearchSorted(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes,
                            void *stream, void *extra) {
  // Parameter list: [sorted_sequence, values, sorter, dtype, right, output]
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  auto at_sorted_sequence = tensors[0];
  auto at_values = tensors[1];
  auto at_output = tensors[nparam - 1];

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  constexpr size_t sorter_idx = 2;
  constexpr size_t dtype_idx = 3;
  constexpr size_t right_idx = 4;

  c10::optional<at::Tensor> at_sorter = c10::nullopt;
  if (!input_utils.IsNoneInput(sorter_idx)) {
    at_sorter = tensors[sorter_idx];
  }

  auto at_dtype = input_utils.GetScalarTypeInput(dtype_idx);
  bool out_int32 = at_dtype == at::ScalarType::Int;
  bool right = input_utils.GetBoolInput(right_idx);

  at::searchsorted_out(at_output, at_sorted_sequence, at_values, out_int32, right, c10::nullopt, at_sorter);

  return 0;
}

}  // namespace aten_op
}  // namespace op_plugin
