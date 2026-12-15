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

extern "C" int L1LossExt(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                         void *extra) {
  // Parameter list: [input, target, reduction, output]
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  auto input = tensors[0];
  auto target = tensors[1];
  auto output = tensors[nparam - 1];

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  int64_t pt_reduction = at::Reduction::Mean;

  if (!input_utils.IsNoneInput(2)) {
    auto ms_reduction = input_utils.GetIntInput(2);
    // MindSpore: 0=Sum, 1=Mean, 2=None
    switch (ms_reduction) {
      case 0:  // Sum
        pt_reduction = at::Reduction::Sum;
        break;
      case 1:  // Mean
        pt_reduction = at::Reduction::Mean;
        break;
      case 2:  // None
        pt_reduction = at::Reduction::None;
        break;
      default:
        // Keep default
        break;
    }
  }

  auto result = at::l1_loss(input, target, pt_reduction);
  output.copy_(result);
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
