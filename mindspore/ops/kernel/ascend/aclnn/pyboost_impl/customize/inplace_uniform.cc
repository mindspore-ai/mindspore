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

#include "kernel/ascend/aclnn/pyboost_impl/customize/inplace_uniform.h"
#include <memory>
#include <string>
#include "kernel/ascend/aclnn/random_generator.h"
#include "ir/generator.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
double GetScalarValue(const std::shared_ptr<Scalar> &scalar, const string &scalar_name) {
  if (scalar->isa<BoolImm>()) {
    return GetValue<bool>(scalar);
  } else if (scalar->isa<Int32Imm>()) {
    return GetValue<int32_t>(scalar);
  } else if (scalar->isa<Int64Imm>()) {
    return GetValue<int64_t>(scalar);
  } else if (scalar->isa<FP32Imm>()) {
    return GetValue<float>(scalar);
  } else if (scalar->isa<FP64Imm>()) {
    return GetValue<double>(scalar);
  } else {
    MS_EXCEPTION(TypeError) << "For Pyboost InplaceUniform, the input " << scalar_name
                            << " does not support dtype: " << scalar->type_name();
  }
}
}  // namespace

tensor::TensorPtr InplaceUniformAscendCustomize(const tensor::TensorPtr &input_tensor, const ScalarPtr &from,
                                                const ScalarPtr &to,
                                                const std::optional<random::GeneratorPtr> &generator) {
  MS_LOG(DEBUG) << "aclnnInplaceUniform call start";

  // Convert ValuePtr to c++ scalar
  double from_imm = GetScalarValue(from, "from");
  double to_imm = GetScalarValue(to, "to");

  TensorToDevice(input_tensor);

  auto gen = ResolveAscendGenerator(generator, CurrentDeviceContext::get()->device_context_key().device_id_);
  EnsurePytorchRandomModeInitialized();
  auto [seed_imm, offset_imm] = gen->PhiloxEngineInputs(RandomIncrement(input_tensor));
  DISPATCH_ACLNN(aclnnInplaceUniform, input_tensor, from_imm, to_imm, static_cast<uint64_t>(seed_imm),
                 static_cast<uint64_t>(offset_imm));
  return input_tensor;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
