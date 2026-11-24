/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_ASCEND_ACLNN_DROPOUT_GENERATOR_H_
#define MINDSPORE_ASCEND_ACLNN_DROPOUT_GENERATOR_H_
#include "kernel/ascend/aclnn/random_generator.h"
#include "kernel/ascend/acl_ir/op_api_convert.h"

namespace mindspore::kernel {
inline uint64_t DropoutIncrement(const ShapeVector &shape) {
  // PTA _npu_dropout uses calc_counter_offset(nelem, UNROLL_4). DropoutV3 does not
  // support aclnnSetPytorchRandom, so it must not configure the global switch.
  if (!ascend_soc::IsAclnnOnly()) {
    return 12;
  }
  uint64_t numel = 1;
  for (auto dim : shape) {
    if (dim == 0) return 0;
    if (dim < 0 || numel > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(dim)) {
      MS_EXCEPTION(ValueError) << "Dropout requires a concrete, non-overflowing input shape at execution.";
    }
    numel *= static_cast<uint64_t>(dim);
  }
  constexpr uint64_t kThreads = 256;
  constexpr uint64_t kMaxBlocks = 624;
  constexpr uint64_t kUnroll = 4;
  auto blocks = std::min((numel - 1) / kThreads + 1, kMaxBlocks);
  return ((numel - 1) / (kThreads * blocks * kUnroll) + 1) * kUnroll;
}

inline bool UseDropoutV3Grad() {
  return ascend_soc::IsAclnnOnly() && device::ascend::GetOpApiFunc("aclnnDropoutV3Grad") != nullptr &&
         device::ascend::GetOpApiFunc("aclnnDropoutV3GradGetWorkspaceSize") != nullptr;
}
}  // namespace mindspore::kernel
#endif
