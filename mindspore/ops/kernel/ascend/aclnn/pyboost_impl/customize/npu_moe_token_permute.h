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

#ifndef MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_NPU_MOE_TOKEN_PERMUTE_H_
#define MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_NPU_MOE_TOKEN_PERMUTE_H_

#include <memory>
#include <optional>
#include <tuple>
#include "ir/scalar.h"
#include "ir/tensor.h"

namespace mindspore::kernel::pyboost {
std::tuple<tensor::TensorPtr, tensor::TensorPtr> NpuMoeTokenPermuteAscendCustomize(
  const tensor::TensorPtr &tokens, const tensor::TensorPtr &indices, const std::optional<Int64ImmPtr> &num_out_tokens,
  const BoolImmPtr &padded_mode);
}  // namespace mindspore::kernel::pyboost
#endif  // MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_NPU_MOE_TOKEN_PERMUTE_H_
