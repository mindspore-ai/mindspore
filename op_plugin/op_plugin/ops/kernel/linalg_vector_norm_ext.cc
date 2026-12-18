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
extern "C" int LinalgVectorNorm(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes,
                                void *stream, void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  auto at_input = tensors[0];
  auto at_output = tensors[nparam - 1];

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  constexpr size_t ord_idx = 1;
  constexpr size_t dim_idx = 2;
  constexpr size_t keepdim_idx = 3;
  constexpr size_t dtype_idx = 4;

  at::Scalar ord = input_utils.GetScalarInput(ord_idx);
  bool keepdim = input_utils.GetBoolInput(keepdim_idx);
  auto dtype_opt = input_utils.GetOptionalScalarTypeInput(dtype_idx);

  c10::optional<at::IntArrayRef> dim_opt = c10::nullopt;
  std::vector<int64_t> dim_vec;
  if (!input_utils.IsNoneInput(dim_idx)) {
    dim_vec = input_utils.GetIntVecInput(dim_idx);
    dim_opt = at::IntArrayRef(dim_vec);
  }

  at::linalg_vector_norm_out(at_output, at_input, ord, dim_opt, keepdim, dtype_opt);
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
