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

#ifndef MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_NPU_ROTARY_MUL_H_
#define MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_NPU_ROTARY_MUL_H_

#include <memory>
#include <optional>
#include "ir/scalar.h"
#include "ir/tensor.h"

namespace mindspore::kernel::pyboost {
tensor::TensorPtr NpuRotaryMulAscendCustomize(const tensor::TensorPtr &x, const tensor::TensorPtr &r1,
                                              const tensor::TensorPtr &r2, const StringImmPtr &rotary_mode,
                                              const std::optional<tensor::TensorPtr> &rotate);
}  // namespace mindspore::kernel::pyboost
#endif  // MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_NPU_ROTARY_MUL_H_
