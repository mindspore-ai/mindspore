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

namespace {
c10::optional<c10::string_view> GetReduceMode(int64_t reduce) {
  if (reduce == 1) {
    return c10::optional<c10::string_view>("add");
  }
  if (reduce == 2) {
    return c10::optional<c10::string_view>("multiply");
  }
  return c10::nullopt;
}
}  // namespace

namespace op_plugin {
namespace aten_op {

extern "C" int InplaceScatterValueReduce(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes,
                                         void *stream, void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  auto at_input = tensors[0];
  auto at_index = tensors[2];
  auto at_output = tensors[nparam - 1];

  KernelInputUtils input_utils(*static_cast<KernelInputInfo *>(extra));
  auto dim = input_utils.GetIntInput(1);
  auto value = input_utils.GetScalarInput(3);
  auto reduce = input_utils.GetIntInput(4);
  auto reduce_mode = GetReduceMode(reduce);
  if (!reduce_mode.has_value()) {
    return -1;
  }

  at::scatter_out(at_output, at_input, dim, at_index, value, reduce_mode.value());
  return 0;
}

}  // namespace aten_op
}  // namespace op_plugin
