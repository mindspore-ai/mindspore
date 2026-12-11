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

extern "C" int NonZeroExt(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                          void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);

  auto at_input = tensors[0];

  auto result = at::nonzero(at_input);
  auto result_tuple = result.unbind(1);
  size_t num_outputs = result_tuple.size();

  EnsureOutputShapeInfo(input_info, num_outputs);

  for (size_t i = 0; i < num_outputs; ++i) {
    auto &calculated_tensor = result_tuple[i];
    SetComputedOutputShape(input_info, i, {calculated_tensor.sizes().begin(), calculated_tensor.sizes().end()});

    int out_idx = nparam - num_outputs + i;
    if (calculated_tensor.numel() > 0) {
      tensors[out_idx].slice(0, 0, calculated_tensor.size(0)).copy_(calculated_tensor);
    }
  }

  return 0;
}

REGISTER_COMPUTE_DEPEND_OP(NonZeroExt)

}  // namespace aten_op
}  // namespace op_plugin
