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
#include <torch/extension.h>
#include <vector>
#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {

extern "C" int Norm(int nparam, void **params, int *ndims,
                    int64_t **shapes, const char **dtypes, void *stream,
                    void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes,
                                      dtypes, extra, c10::kCPU);
  const auto &at_input = tensors[0];
  auto &at_output = tensors[nparam - 1];

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  c10::optional<c10::Scalar> ord_opt = c10::nullopt;
  if (!input_utils.IsNoneInput(1)) {
    ord_opt = input_utils.GetScalarInput(1);
  }

  c10::optional<at::IntArrayRef> dim_opt = c10::nullopt;
  std::vector<int64_t> dim_vec;
  if (!input_utils.IsNoneInput(2)) {
    dim_vec = input_utils.GetIntVecInput(2);
    dim_opt = at::IntArrayRef(dim_vec);
  }

  bool keepdim = input_utils.GetBoolInput(3);
  c10::optional<at::ScalarType> dtype_opt = input_utils.GetOptionalScalarTypeInput(4);

  at::linalg_norm_out(at_output, at_input, ord_opt, dim_opt, keepdim, dtype_opt);
  return 0;
}

}  // namespace aten_op
}  // namespace op_plugin
