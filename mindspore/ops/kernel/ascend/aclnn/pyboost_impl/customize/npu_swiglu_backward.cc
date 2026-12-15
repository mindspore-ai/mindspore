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

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_swiglu_backward.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"

namespace mindspore::kernel::pyboost {
tensor::TensorPtr NpuSwigluBackwardAscendCustomize(const tensor::TensorPtr &grad_output_tensor,
                                                   const tensor::TensorPtr &input_tensor, const Int64ImmPtr &dim) {
  auto output = InferOutput<1>(prim::kPrimNpuSwigluBackward, grad_output_tensor, input_tensor, dim);
  const auto dim_value = GetValue<int64_t>(dim);
  TensorToDevice(grad_output_tensor, input_tensor);
  TensorMalloc(output);
  DISPATCH_ACLNN(aclnnSwiGluGrad, grad_output_tensor, input_tensor, dim_value, output);
  return output;
}
}  // namespace mindspore::kernel::pyboost
