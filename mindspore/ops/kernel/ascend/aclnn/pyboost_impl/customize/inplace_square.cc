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

#include "kernel/ascend/aclnn/pyboost_impl/customize/inplace_square.h"
#include <memory>
#include "infer/ops_func_impl/inplace_square.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr InplaceSquareAscendCustomize(const tensor::TensorPtr &input_tensor) {
  ops::CheckInplaceSquareDtype("InplaceSquare", input_tensor->data_type());
  TensorToDevice(input_tensor);
  // ATen square_ delegates to pow_.Scalar with an integer exponent of two.
  ScalarPtr exponent = std::make_shared<Int64Imm>(2);
  DISPATCH_ACLNN(aclnnInplacePowTensorScalar, input_tensor, exponent);
  return input_tensor;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
