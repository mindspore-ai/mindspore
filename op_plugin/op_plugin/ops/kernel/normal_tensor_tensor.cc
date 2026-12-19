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
#include "utils/random_utils.h"

namespace op_plugin {
namespace aten_op {
extern "C" int NormalTensorTensor(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes,
                                  void *stream, void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  const at::Tensor &at_mean = tensors[0];
  const at::Tensor &at_std = tensors[1];
  const at::Tensor &at_seed = tensors[2];
  const at::Tensor &at_offset = tensors[3];
  at::Tensor &at_output = tensors[nparam - 1];

  auto gen = MakeCPUGenerator(at_seed, at_offset);
  at::normal_out(at_output, at_mean, at_std, gen);

  return 0;
}

}  // namespace aten_op
}  // namespace op_plugin
