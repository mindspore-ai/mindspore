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
#include "kernel/ascend/aclnn/pyboost_impl/customize/randint_like.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "include/pynative/utils/pyboost/functions/composite/composite_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "plugin/ascend/res_manager/stream_manager/ascend_stream_manager.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "primitive/auto_generate/gen_ops_primitive_r.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr RandIntLikeAscendCustomize(const tensor::TensorPtr &tensor_tensor, const Int64ImmPtr low,
                                             const Int64ImmPtr high,
                                             const std::optional<random::GeneratorPtr> &generator,
                                             const std::optional<Int64ImmPtr> &dtype,
                                             const std::optional<Int64ImmPtr> &device) {
  CheckLikeRandomDeviceSupported("randint_like_ext", tensor_tensor, device);
  auto output = InferOutput<1>(prim::kPrimRandIntLike, tensor_tensor, low, high, generator, dtype, device);
  auto low_imm = GetValueWithCheck<int64_t>(low);
  auto high_imm = GetValueWithCheck<int64_t>(high);

  TensorMalloc(output);

  auto gen = ResolveAscendGenerator(generator, CurrentDeviceContext::get()->device_context_key().device_id_);
  EnsurePytorchRandomModeInitialized();
  auto [seed_imm, offset_imm] =
    gen->PhiloxEngineInputs(RandomIncrement(output, static_cast<uint64_t>(high_imm) - static_cast<uint64_t>(low_imm)));
  DISPATCH_ACLNN(aclnnInplaceRandom, output, low_imm, high_imm, seed_imm, offset_imm);
  return output;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
