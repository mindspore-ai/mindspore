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

#include <memory>
#include <vector>
#include "ir/tensor.h"
#include "ir/value.h"
#include "include/runtime/hardware_abstract/device_context/device_context_manager.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "mindspore/core/include/utils/shape_utils.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {

inline void CheckMetaNormal(const tensor::TensorPtr &input, const ScalarPtr &std) {
  auto std_value = GetScalarCastValue<double>("InplaceNormal", std);
  if (!(std_value >= 0.0)) {
    MS_EXCEPTION(RuntimeError) << "normal expects std >= 0.0, but found std " << std_value;
  }
  if (!PyBoostUtils::IsFloat(input) && !PyBoostUtils::IsComplex(input)) {
    MS_EXCEPTION(RuntimeError) << "normal expects a floating-point or complex dtype, but got "
                               << input->Dtype()->ToString();
  }
}

inline void CheckInferShapeDynamic(std::string op_name, std::vector<tensor::TensorPtr> outputs_) {
  auto backend = DeviceManagerConf::GetInstance()->device_type();
  if (backend == device::DeviceType::kMeta) {
    for (const auto &output : outputs_) {
      ShapeVector shape = output->shape();
      bool is_dynamic = IsDynamic(shape);
      if (is_dynamic) {
        MS_LOG(EXCEPTION) << "The operator " << op_name
                          << " don't support meta device, because the output is dynamic shape.";
      }
    }
  }
}

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
