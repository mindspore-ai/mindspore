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
#include "kernel/ascend/aclnn/pyboost_impl/customize/rand_ext.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "include/pynative/utils/pyboost/functions/composite/composite_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "plugin/ascend/res_manager/stream_manager/ascend_stream_manager.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "primitive/auto_generate/gen_ops_primitive_r.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr RandExtAscendCustomize(const ValueTuplePtr &shape,
                                         const std::optional<random::GeneratorPtr> &generator,
                                         const std::optional<Int64ImmPtr> &dtype,
                                         const std::optional<Int64ImmPtr> &device,
                                         const std::optional<BoolImmPtr> &pin_memory) {
  CheckRandomDeviceSupported("rand_ext", device);
  auto output = InferOutput<1>(prim::kPrimRandExt, shape, generator, dtype, device, pin_memory);
  if (pin_memory.has_value() && pin_memory.value()->value()) {
    HandlePinMemory({output}, device::DeviceType::kAscend);
  }
  TensorMalloc(output);
  constexpr double from_imm = 0.0;
  constexpr double to_imm = 1.0;
  auto gen = ResolveAscendGenerator(generator, CurrentDeviceContext::get()->device_context_key().device_id_);
  EnsurePytorchRandomModeInitialized();
  auto [seed_imm, offset_imm] = gen->PhiloxEngineInputs(RandomIncrement(output));
  DISPATCH_ACLNN(aclnnInplaceUniform, output, from_imm, to_imm, seed_imm, offset_imm);
  return output;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
