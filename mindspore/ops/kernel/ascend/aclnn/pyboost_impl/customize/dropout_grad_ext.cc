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

#include "kernel/ascend/aclnn/pyboost_impl/customize/dropout_grad_ext.h"
#include "plugin/ascend/res_manager/stream_manager/ascend_stream_manager.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "primitive/auto_generate/gen_ops_primitive_d.h"
#include "include/pynative/utils/pyboost/functions/auto_generate/functions.h"
#include "kernel/ascend/aclnn/dropout_generator.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr DropoutGradExtAscendCustomize(const TensorPtr &input, const TensorPtr &mask, const FP32ImmPtr &p) {
  const auto p_value = static_cast<double>(p->value());
  // Match PTA's A5 dispatch, retaining DoMask when the V3Grad API is unavailable.
  const bool use_v3_grad = UseDropoutV3Grad();
  if (p_value == 0.0) {
    return clone(input);
  }
  if (p_value == 1.0) {
    return zeros_like_ext(input, std::nullopt, std::nullopt);
  }
  auto output = InferOutput<1>(prim::kPrimDropoutGradExt, input, mask, p);
  TensorToDevice(input, mask);
  TensorMalloc(output);
  if (use_v3_grad) {
    if (input->DataSize() != 0) {
      // Keep the original dropout scale; do not reconstruct p from a rounded scale.
      const double scale = 1.0 / (1.0 - p_value);
      DISPATCH_ACLNN(aclnnDropoutV3Grad, input, mask, scale, output);
    }
  } else {
    DISPATCH_ACLNN(aclnnDropoutDoMask, input, mask, p_value, output);
  }
  return output;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
