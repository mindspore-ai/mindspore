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

#include <string>
#include <vector>

#include "ops/op_enum.h"
#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {

extern "C" int Meshgrid(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                        void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);
  const auto input_size = static_cast<int64_t>(input_info.GetInputSize());

  const auto tensor_input_num = input_size - 1;
  const auto output_num = static_cast<int64_t>(nparam) - input_size;

  int64_t indexing_enum = input_utils.GetIntInput(static_cast<size_t>(input_size - 1));
  c10::string_view indexing = (indexing_enum == Indexing::XY) ? "xy" : "ij";

  std::vector<at::Tensor> at_inputs;
  at_inputs.reserve(static_cast<size_t>(tensor_input_num));
  for (int64_t i = 0; i < tensor_input_num; ++i) {
    at_inputs.push_back(tensors[static_cast<size_t>(i)]);
  }

  auto at_results = at::meshgrid(at_inputs, indexing);

  for (int64_t i = 0; i < output_num; ++i) {
    auto at_output = tensors[static_cast<size_t>(input_size + i)];
    at_output.copy_(at_results[static_cast<size_t>(i)]);
  }

  EnsureOutputShapeInfo(input_info, static_cast<size_t>(output_num));
  for (int64_t i = 0; i < output_num; ++i) {
    const auto &result = at_results[static_cast<size_t>(i)];
    SetComputedOutputShape(input_info, static_cast<size_t>(i), {result.sizes().begin(), result.sizes().end()});
  }

  return 0;
}

REGISTER_COMPUTE_DEPEND_OP(Meshgrid)

}  // namespace aten_op
}  // namespace op_plugin
