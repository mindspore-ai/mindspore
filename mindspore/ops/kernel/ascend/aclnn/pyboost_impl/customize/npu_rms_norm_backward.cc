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

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_rms_norm_backward.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"

namespace mindspore::kernel::pyboost {
std::tuple<tensor::TensorPtr, tensor::TensorPtr> NpuRmsNormBackwardAscendCustomize(
  const tensor::TensorPtr &dy_tensor, const tensor::TensorPtr &input_tensor, const tensor::TensorPtr &gamma_tensor,
  const tensor::TensorPtr &rstd_tensor) {
  auto outputs = InferOutput<2>(prim::kPrimNpuRmsNormBackward, dy_tensor, input_tensor, gamma_tensor, rstd_tensor);
  TensorToDevice(dy_tensor, input_tensor, gamma_tensor, rstd_tensor);
  TensorMalloc(outputs);
  DISPATCH_ACLNN(aclnnRmsNormGrad, dy_tensor, input_tensor, rstd_tensor, gamma_tensor, std::get<0>(outputs),
                 std::get<1>(outputs));
  return outputs;
}
}  // namespace mindspore::kernel::pyboost
