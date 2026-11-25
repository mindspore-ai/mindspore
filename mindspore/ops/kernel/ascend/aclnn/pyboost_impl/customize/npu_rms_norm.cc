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

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_rms_norm.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"
#include "ops_utils/op_utils.h"

namespace mindspore::kernel::pyboost {
std::tuple<tensor::TensorPtr, tensor::TensorPtr> NpuRmsNormAscendCustomize(const tensor::TensorPtr &input_tensor,
                                                                           const tensor::TensorPtr &gamma_tensor,
                                                                           const FP32ImmPtr &epsilon) {
  auto outputs = InferOutput<2>(prim::kPrimNpuRmsNorm, input_tensor, gamma_tensor, epsilon);
  const auto epsilon_imm = ops::GetDoubleValueFromScalar(epsilon);
  TensorToDevice(input_tensor, gamma_tensor);
  TensorMalloc(outputs);
  DISPATCH_ACLNN(aclnnRmsNorm, input_tensor, gamma_tensor, epsilon_imm, std::get<0>(outputs), std::get<1>(outputs));
  return outputs;
}
}  // namespace mindspore::kernel::pyboost
