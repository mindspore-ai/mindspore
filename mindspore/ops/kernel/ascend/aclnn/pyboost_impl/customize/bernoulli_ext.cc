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

#include "kernel/ascend/aclnn/random_generator.h"
#include "ir/generator.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/bernoulli_ext.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "plugin/ascend/res_manager/stream_manager/ascend_stream_manager.h"
#include "primitive/auto_generate/gen_ops_primitive_b.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr BernoulliExtAscendCustomize(const TensorPtr &input_tensor,
                                              const std::optional<random::GeneratorPtr> &generator) {
  auto output = InferOutput<1>(prim::kPrimBernoulliExt, input_tensor, generator);

  TensorToDevice(input_tensor);
  TensorMalloc(output);
  if (input_tensor->DataSize() == 0) {
    return output;
  }
  auto gen = ResolveAscendGenerator(generator, CurrentDeviceContext::get()->device_context_key().device_id_);
  auto [seed_imm, offset_imm] = gen->PhiloxEngineInputs(12);
  DISPATCH_ACLNN(aclnnInplaceBernoulliTensor, output, input_tensor, seed_imm, offset_imm);
  return output;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
