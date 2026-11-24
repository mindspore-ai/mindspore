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

#include "ir/generator.h"
#include "mindspore/ops/kernel/cpu/pyboost/customize/randint_like.h"
#include "include/pynative/utils/pyboost/functions/composite/randint_like.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr RandIntLikeCPUCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &tensor_tensor,
                                          const Int64ImmPtr low, const Int64ImmPtr high,
                                          const std::optional<random::GeneratorPtr> &generator,
                                          const std::optional<Int64ImmPtr> &dtype,
                                          const std::optional<Int64ImmPtr> &device) {
  auto out = randint_like(tensor_tensor, low, high, generator, dtype, device);
  op->set_outputs({out});
  return out;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
