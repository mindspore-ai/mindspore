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

extern "C" int Col2ImExt(int nparam, void **params, int *ndims, int64_t **shapes,
                         const char **dtypes, void *stream, void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);

  auto at_input = tensors[0];
  auto at_output = tensors[nparam - 1];

  auto output_size = input_utils.GetIntVecInput(1);
  auto kernel_size = input_utils.GetIntVecInput(2);
  auto dilation = input_utils.GetIntVecInput(3);
  auto padding = input_utils.GetIntVecInput(4);
  auto stride = input_utils.GetIntVecInput(5);

  at::col2im_out(at_output, at_input, output_size, kernel_size, dilation, padding, stride);
  return 0;
}

}  // namespace aten_op
}  // namespace op_plugin
