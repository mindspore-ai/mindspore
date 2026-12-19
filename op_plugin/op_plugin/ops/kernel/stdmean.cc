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
#include <iostream>

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {
extern "C" int StdMean(int nparam, void **params, int *ndims,
                       int64_t **shapes, const char **dtypes, void *stream,
                       void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes,
                                      dtypes, extra, c10::kCPU);
  auto at_input = tensors[0];
  auto at_std = tensors[nparam-2];
  auto at_mean = tensors[nparam-1];

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  // Get correction parameter (int), default is 1
  auto at_correction = 1;
  if (!input_utils.IsNoneInput(2)) {
    at_correction = input_utils.GetIntInput(2);
  }

  // Get keepdim parameter (bool), default is false
  auto at_keepdim = false;
  if (!input_utils.IsNoneInput(3)) {
    at_keepdim = input_utils.GetBoolInput(3);
  }

  // Get dim parameter (optional)
  if (input_utils.IsNoneInput(1)) {
    // No dim specified, reduce over all dimensions
    at::std_mean_out(at_std, at_mean, at_input, c10::nullopt,
      at_correction, at_keepdim);
  } else {
    // Get dim parameter (tuple[int])
    auto dim_vec = input_utils.GetIntVecInput(1);
    at::IntArrayRef at_dim(dim_vec);
    at::std_mean_out(at_std, at_mean, at_input, at_dim,
                  at_correction, at_keepdim);
  }

  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
