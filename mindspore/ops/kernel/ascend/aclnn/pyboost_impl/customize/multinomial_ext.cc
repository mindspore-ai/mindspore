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

#include "kernel/ascend/aclnn/pyboost_impl/customize/multinomial_ext.h"
#include "kernel/ascend/aclnn/random_generator.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "primitive/auto_generate/gen_ops_primitive_m.h"

namespace mindspore::kernel::pyboost {
tensor::TensorPtr MultinomialExtAscendCustomize(const tensor::TensorPtr &input, const Int64ImmPtr &num_samples,
                                                const BoolImmPtr &replacement,
                                                const std::optional<random::GeneratorPtr> &generator) {
  auto output = InferOutput<1>(prim::kPrimMultinomialExt, input, num_samples, replacement, generator);
  const auto samples = num_samples->value();
  const auto replace = replacement->value();
  const auto increment = MultinomialIncrement(input->shape(), samples, replace);
  const auto device_id = CurrentDeviceContext::get()->device_context_key().device_id_;
  auto gen = ResolveAscendGenerator(generator, device_id);
  TensorToDevice(input);
  TensorMalloc(output);
  auto state = gen->PhiloxEngineInputs(increment);
  DISPATCH_ACLNN(aclnnMultinomial, input, samples, replace, state.seed, state.offset, output);
  return output;
}
}  // namespace mindspore::kernel::pyboost
