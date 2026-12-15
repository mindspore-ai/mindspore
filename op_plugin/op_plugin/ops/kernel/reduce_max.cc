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
#include <vector>

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {

/**
 * @brief CPU kernel implementation of ReduceMax using PyTorch ATen.
 *
 * This kernel is used by MindSpore reduction ops (e.g. mint.amax) on CPU.
 * It aligns behavior with `torch.amax`, including dtype support (bool) and
 * NaN propagation semantics.
 *
 * Input/Output convention:
 * - `params[0]`: input tensor
 * - reduction axes is provided via `KernelInputInfo` (extra) at index 1
 *   (None or int vector)
 * - keepdims is provided via `KernelInputInfo` (extra) at index 2 (bool)
 * - `params[nparam - 1]`: output tensor
 *
 * @return 0 on success; non-zero on failure.
 */
extern "C" int ReduceMax(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                         void *extra) {
  (void)stream;
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);

  const auto &at_input = tensors[0];
  auto &at_output = tensors[nparam - 1];

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  const bool keepdims = input_utils.GetBoolInput(2);
  if (input_utils.IsNoneInput(1)) {
    at::amax_out(at_output, at_input, at::IntArrayRef{}, keepdims);
  } else {
    auto dim_vec = input_utils.GetIntVecInput(1);
    at::amax_out(at_output, at_input, at::IntArrayRef(dim_vec), keepdims);
  }
  return 0;
}

}  // namespace aten_op
}  // namespace op_plugin
