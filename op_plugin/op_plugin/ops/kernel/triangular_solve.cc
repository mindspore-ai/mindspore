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

extern "C" int TriangularSolve(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes,
                                void *stream, void *extra) {
  // Parameter list: [rhs, matrix, upper, transpose, unitriangular, solution, cloned_coefficient]
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  auto at_rhs = tensors[0];
  auto at_matrix = tensors[1];
  auto at_solution = tensors[nparam - 2];
  auto at_cloned_coefficient = tensors[nparam - 1];

  bool upper = input_utils.GetBoolInput(2);
  bool transpose = input_utils.GetBoolInput(3);
  bool unitriangular = input_utils.GetBoolInput(4);

  at::triangular_solve_out(at_solution, at_cloned_coefficient, at_rhs, at_matrix, upper, transpose, unitriangular);

  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
