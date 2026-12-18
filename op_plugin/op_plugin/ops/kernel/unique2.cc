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
extern "C" int Unique2(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                       void *extra) {
  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);
  bool sorted = input_utils.GetBoolInput(1);
  bool return_inverse = input_utils.GetBoolInput(2);
  bool return_counts = input_utils.GetBoolInput(3);

  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  auto at_input = tensors[0];
  auto at_output = tensors[nparam - 3];
  auto at_inverse = tensors[nparam - 2];
  auto at_counts = tensors[nparam - 1];

  at::_unique2_out(at_output, at_inverse, at_counts, at_input, sorted, return_inverse, return_counts);

  EnsureOutputShapeInfo(input_info, 3);
  SetComputedOutputShape(input_info, 0, {at_output.sizes().begin(), at_output.sizes().end()});
  if (return_inverse) {
    SetComputedOutputShape(input_info, 1, {at_inverse.sizes().begin(), at_inverse.sizes().end()});
  } else {
    SetComputedOutputShape(input_info, 1, {});
  }
  if (return_counts) {
    SetComputedOutputShape(input_info, 2, {at_counts.sizes().begin(), at_counts.sizes().end()});
  } else {
    SetComputedOutputShape(input_info, 2, {});
  }

  return 0;
}

REGISTER_COMPUTE_DEPEND_OP(Unique2)

}  // namespace aten_op
}  // namespace op_plugin
