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

extern "C" int NonZero(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                       void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);

  auto at_input = tensors[0];
  auto at_output = tensors[nparam - 1];
  auto result = at::nonzero(at_input);
  EnsureOutputShapeInfo(input_info, 1);
  SetComputedOutputShape(input_info, 0, {result.sizes().begin(), result.sizes().end()});
  int64_t real_num = result.size(0);
  if (real_num > 0) {
      at_output.slice(0, 0, real_num).copy_(result);
  }

  return 0;
}

REGISTER_COMPUTE_DEPEND_OP(NonZero)

}  // namespace aten_op
}  // namespace op_plugin
