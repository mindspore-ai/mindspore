/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "ir/generator.h"
#include "include/pynative/utils/pyboost/functions/composite/rand_ext.h"
#include "include/pynative/utils/pyboost/functions/composite/empty.h"
#include "include/pynative/utils/pyboost/functions/composite/composite_utils.h"
#include "include/pynative/utils/pyboost/functions/auto_generate/functions.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr rand_ext(const ValueTuplePtr &shape, const std::optional<random::GeneratorPtr> &generator,
                           const std::optional<Int64ImmPtr> &dtype, const std::optional<Int64ImmPtr> &device,
                           const std::optional<BoolImmPtr> &pin_memory) {
  tensor::TensorPtr output_empty = empty(shape, dtype, device, pin_memory.value_or(std::make_shared<BoolImm>(false)));
  if (output_empty->device_address() != nullptr &&
      output_empty->device_address()->GetDeviceType() == device::DeviceType::kMeta) {
    return output_empty;
  }
  tensor::TensorPtr output =
    inplace_uniform(output_empty, std::make_shared<FP32Imm>(0.), std::make_shared<FP32Imm>(1.), generator);
  return output;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
