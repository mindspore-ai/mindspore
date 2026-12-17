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

#include "kernel/ascend/aclnn/pyboost_impl/customize/inplace_sub_ext.h"
#include <memory>
#include "plugin/ascend/res_manager/stream_manager/ascend_stream_manager.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"

namespace mindspore {
namespace kernel {
namespace pyboost {

tensor::TensorPtr InplaceSubExtAscendCustomize(const TensorPtr &input_tensor, const TensorPtr &other_tensor,
                                               const ScalarPtr &alpha) {
  MS_LOG(DEBUG) << "Call InplaceSubExt start";
  if ((PyBoostUtils::IsBool(alpha) && (!PyBoostUtils::IsBool(input_tensor) || !PyBoostUtils::IsBool(other_tensor)))) {
    MS_EXCEPTION(TypeError) << "For InplaceSubExt"
                            << ", Boolean alpha only supported for Boolean results.";
  }
  if (PyBoostUtils::IsFloat(alpha) && !PyBoostUtils::IsComplex(input_tensor) &&
      (!PyBoostUtils::IsFloat(input_tensor) || !PyBoostUtils::IsFloat(other_tensor))) {
    MS_EXCEPTION(TypeError) << "For InplaceSubExt"
                            << ", For integral input tensors, argument alpha must not be a floating point number";
  }
  TensorToDevice(input_tensor, other_tensor);
  // Check Memory Partial Overlap
  mindspore::pyboost::CheckMemoryOverlap({input_tensor, other_tensor}, {input_tensor});
  DISPATCH_ACLNN(aclnnInplaceSub, input_tensor, other_tensor, alpha);
  return input_tensor;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
