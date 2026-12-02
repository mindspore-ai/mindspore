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

#include "kernel/ascend/aclnn/pyboost_impl/customize/rsub_tensor.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "kernel/ascend/aclnn/pyboost_impl/struct_infer/structure_dtype.h"
#include "kernel/ascend/aclnn/pyboost_impl/struct_infer/structure_size.h"
#include "mindspore/ops/ops_utils/op_utils.h"

namespace mindspore::kernel::pyboost {
tensor::TensorPtr RsubTensorAscendCustomize(const tensor::TensorPtr &input, const tensor::TensorPtr &other,
                                            const ScalarPtr &alpha) {
  MS_EXCEPTION_IF_NULL(input);
  MS_EXCEPTION_IF_NULL(other);
  MS_EXCEPTION_IF_NULL(alpha);
  auto output_shape = op_infer::broadcast_ops_npu_output_size(input, other);
  auto output_dtype = op_infer::ResultType(input, other);
  auto output = PyBoostUtils::CreateOutTensor(output_dtype, output_shape);
  auto alpha_real = ops::FetchRealScalar(alpha);
  const bool other_cpu_scalar = other->DataDim() == 0 && other->device_type() == device::DeviceType::kCPU;
  if (other_cpu_scalar) {
    auto other_scalar = PyBoostUtils::CpuTensorToScalar(other);
    TensorToDevice(input);
    TensorMalloc(output);
    DISPATCH_ACLNN(aclnnRsubs, input, other_scalar, alpha_real, output);
  } else {
    TensorToDevice(input, other);
    TensorMalloc(output);
    DISPATCH_ACLNN(aclnnRsub, input, other, alpha_real, output);
  }
  return output;
}
}  // namespace mindspore::kernel::pyboost
