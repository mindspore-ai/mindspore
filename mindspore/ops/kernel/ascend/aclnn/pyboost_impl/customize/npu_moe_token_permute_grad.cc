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

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_moe_token_permute_grad.h"
#include <cstdint>
#include "include/pynative/utils/pyboost/infer_output.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"

namespace mindspore::kernel::pyboost {
tensor::TensorPtr NpuMoeTokenPermuteGradAscendCustomize(const tensor::TensorPtr &tokens,
                                                        const tensor::TensorPtr &grad_permuted_tokens,
                                                        const tensor::TensorPtr &indices,
                                                        const tensor::TensorPtr &sorted_indices,
                                                        const BoolImmPtr &padded_mode) {
  auto output = InferOutput<1>(prim::kPrimNpuMoeTokenPermuteGrad, tokens, grad_permuted_tokens, indices, sorted_indices,
                               padded_mode);
  const auto padded_mode_value = GetValue<bool>(padded_mode);
  const auto indices_shape = indices->shape();
  const int64_t num_topk = indices_shape.size() == 1 ? 1 : static_cast<int64_t>(indices_shape[1]);
  TensorToDevice(grad_permuted_tokens, sorted_indices);
  TensorMalloc(output);
  DISPATCH_ACLNN(aclnnMoeTokenPermuteGrad, grad_permuted_tokens, sorted_indices, num_topk, padded_mode_value, output);
  return output;
}
}  // namespace mindspore::kernel::pyboost
