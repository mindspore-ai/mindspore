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
#include "kernel/ascend/aclnn/pyboost_impl/customize/normal_float_float.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/normal_std_check.h"
#include "plugin/ascend/res_manager/stream_manager/ascend_stream_manager.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "include/pynative/utils/pyboost/functions/composite/composite_utils.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr NormalFloatFloatAscendCustomize(const ScalarPtr &mean_float, const ScalarPtr &std_float,
                                                  const ValueTuplePtr &size,
                                                  const std::optional<random::GeneratorPtr> &generator,
                                                  const std::optional<Int64ImmPtr> &dtype,
                                                  const std::optional<Int64ImmPtr> &device,
                                                  const std::optional<BoolImmPtr> &pin_memory) {
  MS_LOG(DEBUG) << "NormalFloatFloat call start";
  CheckNormalScalarStd(std_float);
  CheckRandomDeviceSupported("normal", device);
  auto output =
    InferOutput<1>(prim::kPrimNormalFloatFloat, mean_float, std_float, size, generator, dtype, device, pin_memory);
  if (GetDeviceName(nullptr, device) == device::DeviceType::kMeta) {
    std::vector<tensor::TensorPtr> outputs;
    PyBoostUtils::CreateMetaOutputTensor(output->data_type(), output->shape(), &outputs);
    return outputs[0];
  }
  // PTA apply_tensor_without_format creates unpinned NPU storage, even when pin_memory is true.
  auto mean_imm = GetScalarCastValue<float>("NormalFloatFloat", mean_float);
  auto std_imm = GetScalarCastValue<float>("NormalFloatFloat", std_float);

  TensorMalloc(output);

  auto gen = ResolveAscendGenerator(generator, CurrentDeviceContext::get()->device_context_key().device_id_);
  EnsurePytorchRandomModeInitialized();
  auto [seed_imm, offset_imm] = gen->PhiloxEngineInputs(RandomIncrement(output));
  DISPATCH_ACLNN(aclnnNormalFloatFloat, mean_imm, std_imm, seed_imm, offset_imm, output);
  return output;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
