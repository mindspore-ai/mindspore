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

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_rotary_mul_backward.h"
#include <cstdint>
#include <string>
#include "include/pynative/utils/pyboost/infer_output.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"

namespace mindspore::kernel::pyboost {
namespace {
int64_t GetNpuRotaryMulBackwardModeValue(const PrimitivePtr &primitive, const std::string &rotary_mode) {
  if (rotary_mode == "half") {
    return 0;
  }
  if (rotary_mode == "interleave") {
    return 1;
  }
  if (rotary_mode == "quarter") {
    return 2;
  }
  if (rotary_mode == "interleave-half") {
    return 3;
  }
  MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                           << "', 'rotary_mode' should be one of 'half', 'interleave', 'quarter', "
                              "'interleave-half', but got '"
                           << rotary_mode << "'.";
}
}  // namespace

std::tuple<tensor::TensorPtr, tensor::TensorPtr, tensor::TensorPtr> NpuRotaryMulBackwardAscendCustomize(
  const tensor::TensorPtr &grad, const tensor::TensorPtr &input, const tensor::TensorPtr &r1,
  const tensor::TensorPtr &r2, const StringImmPtr &rotary_mode) {
  auto outputs = InferOutput<3>(prim::kPrimNpuRotaryMulBackward, grad, input, r1, r2, rotary_mode);
  const auto mode =
    GetNpuRotaryMulBackwardModeValue(prim::kPrimNpuRotaryMulBackward, GetValue<std::string>(rotary_mode));
  const auto data_type = input->data_type();
  auto dy = grad;
  auto cos = r1;
  auto sin = r2;
  if (grad->data_type() != data_type) {
    dy = PyBoostUtils::CastTensor(grad, data_type, device::DeviceType::kAscend);
  }
  if (r1->data_type() != data_type) {
    cos = PyBoostUtils::CastTensor(r1, data_type, device::DeviceType::kAscend);
  }
  if (r2->data_type() != data_type) {
    sin = PyBoostUtils::CastTensor(r2, data_type, device::DeviceType::kAscend);
  }
  auto [dx, dcos, dsin] = outputs;
  TensorToDevice(dy, cos, sin, input);
  TensorMalloc(outputs);
  DISPATCH_ACLNN(aclnnRotaryPositionEmbeddingGrad, dy, cos, sin, input, mode, dx, dcos, dsin);
  return outputs;
}
}  // namespace mindspore::kernel::pyboost
