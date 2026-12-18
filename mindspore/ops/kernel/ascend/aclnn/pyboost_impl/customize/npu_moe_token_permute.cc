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

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_moe_token_permute.h"
#include <cstdint>
#include <tuple>
#include "include/pynative/utils/pyboost/infer_output.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"

namespace mindspore::kernel::pyboost {
std::tuple<tensor::TensorPtr, tensor::TensorPtr> NpuMoeTokenPermuteAscendCustomize(
  const tensor::TensorPtr &tokens, const tensor::TensorPtr &indices, const std::optional<Int64ImmPtr> &num_out_tokens,
  const BoolImmPtr &padded_mode) {
  auto outputs = InferOutput<2>(prim::kPrimNpuMoeTokenPermute, tokens, indices, num_out_tokens, padded_mode);
  const auto padded_mode_value = GetValue<bool>(padded_mode);
  const auto &permuted_tokens = std::get<0>(outputs);
  const auto &sorted_indices = std::get<1>(outputs);
  const auto actual_num_out_tokens = static_cast<int64_t>(permuted_tokens->shape()[0]);
  TensorToDevice(tokens, indices);
  TensorMalloc(outputs);
  DISPATCH_ACLNN(aclnnMoeTokenPermute, tokens, indices, actual_num_out_tokens, padded_mode_value, permuted_tokens,
                 sorted_indices);
  return outputs;
}
}  // namespace mindspore::kernel::pyboost
