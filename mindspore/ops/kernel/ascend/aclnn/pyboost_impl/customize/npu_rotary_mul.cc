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

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_rotary_mul.h"
#include <cstdint>
#include <string>
#include "include/pynative/utils/pyboost/infer_output.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"

namespace mindspore::kernel::pyboost {
namespace {
int64_t GetRotaryModeValue(const PrimitivePtr &primitive, const std::string &rotary_mode) {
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

tensor::TensorPtr NpuRotaryMulAscendCustomize(const tensor::TensorPtr &x, const tensor::TensorPtr &r1,
                                              const tensor::TensorPtr &r2, const StringImmPtr &rotary_mode,
                                              const std::optional<tensor::TensorPtr> &rotate) {
  auto output = InferOutput<1>(prim::kPrimNpuRotaryMul, x, r1, r2, rotary_mode, rotate);
  const auto mode = GetRotaryModeValue(prim::kPrimNpuRotaryMul, GetValue<std::string>(rotary_mode));
  const auto data_type = x->data_type();
  auto cos = r1;
  auto sin = r2;
  if (r1->data_type() != data_type) {
    cos = PyBoostUtils::CastTensor(r1, data_type, device::DeviceType::kAscend);
  }
  if (r2->data_type() != data_type) {
    sin = PyBoostUtils::CastTensor(r2, data_type, device::DeviceType::kAscend);
  }
  TensorToDevice(x, cos, sin, rotate);
  TensorMalloc(output);
  if (rotate.has_value()) {
    DISPATCH_ACLNN(aclnnRotaryPositionEmbeddingV2, x, cos, sin, mode, rotate.value(), output);
  } else {
    DISPATCH_ACLNN(aclnnRotaryPositionEmbedding, x, cos, sin, mode, output);
  }
  return output;
}
}  // namespace mindspore::kernel::pyboost
