/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "kernel/ascend/aclnn/random_generator.h"
#include "ir/generator.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/inplace_random.h"

#include "kernel/ascend/aclnn/inplace_random_utils.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/inplace_random_default.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/inplace_random_to.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/inplace_random_from.h"

#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "ops_utils/type_dispatch.h"

namespace mindspore {
namespace kernel {
namespace pyboost {

tensor::TensorPtr InplaceRandomAscendCustomize(const tensor::TensorPtr &tensor_tensor, const Int64ImmPtr from,
                                               const std::optional<Int64ImmPtr> &to,
                                               const std::optional<random::GeneratorPtr> &generator) {
  auto from_imm = GetValueWithCheck<int64_t>(from);
  int64_t to_imm;
  if (to.has_value()) {
    to_imm = GetValueWithCheck<int64_t>(to.value());
  } else {
    to_imm = RandomUpperBound(tensor_tensor->data_type());
  }
  CheckRandomBounds(tensor_tensor->data_type(), from_imm, to_imm);
  TensorToDevice(tensor_tensor);

  auto gen = ResolveAscendGenerator(generator, CurrentDeviceContext::get()->device_context_key().device_id_);
  EnsurePytorchRandomModeInitialized();
  auto [seed_imm, offset_imm] = gen->PhiloxEngineInputs(
    RandomIncrement(tensor_tensor, static_cast<uint64_t>(to_imm) - static_cast<uint64_t>(from_imm)));
  DISPATCH_ACLNN(aclnnInplaceRandom, tensor_tensor, from_imm, to_imm, seed_imm, offset_imm);
  return tensor_tensor;
}
tensor::TensorPtr InplaceRandomDefaultAscendCustomize(const tensor::TensorPtr &input,
                                                      const std::optional<random::GeneratorPtr> &generator) {
  if (ascend_soc::IsAclnnOnly() && input->data_type() != kNumberTypeFloat64) {
    TensorToDevice(input);
    auto gen = ResolveAscendGenerator(generator, CurrentDeviceContext::get()->device_context_key().device_id_);
    // PTA's WithoutFromTo path does not configure aclnnSetPytorchRandom.
    auto state = gen->PhiloxEngineInputs(RandomIncrement(input));
    DISPATCH_ACLNN(aclnnInplaceRandomWithoutFromTo, input, state.seed, state.offset);
    return input;
  }
  return InplaceRandomAscendCustomize(input, std::make_shared<Int64Imm>(0), std::nullopt, generator);
}

tensor::TensorPtr InplaceRandomToAscendCustomize(const tensor::TensorPtr &input, const Int64ImmPtr &to,
                                                 const std::optional<random::GeneratorPtr> &generator) {
  return InplaceRandomAscendCustomize(input, std::make_shared<Int64Imm>(0), to, generator);
}

tensor::TensorPtr InplaceRandomFromAscendCustomize(const tensor::TensorPtr &input, const Int64ImmPtr &from,
                                                   const std::optional<Int64ImmPtr> &to,
                                                   const std::optional<random::GeneratorPtr> &generator) {
  return InplaceRandomAscendCustomize(input, from, to, generator);
}

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
