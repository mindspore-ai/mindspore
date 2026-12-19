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

#include <ATen/ops/pad_sequence.h>
#include <torch/extension.h>

#include "utils/op_utils.h"

namespace op_plugin::aten_op {
extern "C" int PadSequence(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes,
                            void *stream, void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra);
  auto output = tensors[nparam - 1];
  tensors.resize(nparam - 4);

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);
  const auto batch_first = input_utils.GetBoolInput(nparam - 4);
  const auto padding_value = input_utils.GetFloatInput(nparam - 3);
  const auto padding_side_value = input_utils.GetIntInput(nparam - 2);
  const auto padding_side = padding_side_value == 0 ? "left" : "right";

  at::Tensor result;
  result = at::pad_sequence(tensors, batch_first, padding_value, padding_side);
  output.copy_(result);
  return 0;
}
}  // namespace op_plugin::aten_op
