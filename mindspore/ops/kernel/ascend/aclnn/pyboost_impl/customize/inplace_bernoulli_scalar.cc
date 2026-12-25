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

#include "kernel/ascend/aclnn/pyboost_impl/customize/inplace_bernoulli_scalar.h"
#include <memory>
#include "kernel/ascend/aclnn/random_generator.h"
#include "ir/generator.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr InplaceBernoulliScalarAscendCustomize(const TensorPtr &input, const FP32ImmPtr &p,
                                                        const std::optional<random::GeneratorPtr> &generator) {
  MS_LOG(DEBUG) << "Call InplaceBernoulliScalar start";
  auto p_scalar = p->cast<ScalarPtr>();
  MS_EXCEPTION_IF_NULL(p_scalar);
  TensorToDevice(input);
  if (input->DataSize() == 0) {
    return input;
  }
  auto gen = ResolveAscendGenerator(generator, CurrentDeviceContext::get()->device_context_key().device_id_);
  EnsurePytorchRandomModeInitialized();
  auto [seed_imm, offset_imm] = gen->PhiloxEngineInputs(RandomIncrement(input));
  DISPATCH_ACLNN(aclnnInplaceBernoulli, input, p_scalar, seed_imm, offset_imm);
  return input;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
