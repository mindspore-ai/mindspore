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

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_swiglu_backward_mx_quant_with_dual_axis.h"
#include <string>
#include "include/pynative/utils/pyboost/infer_output.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/aclnn_tensor_wrapper.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/dynamic_mx_quant_utils.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "ops_utils/op_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"

namespace mindspore::kernel::pyboost {
NpuSwigluBackwardMxQuantWithDualAxisOutputs NpuSwigluBackwardMxQuantWithDualAxisAscendCustomize(
  const tensor::TensorPtr &x, const tensor::TensorPtr &y_grad, const std::optional<tensor::TensorPtr> &group_index,
  const BoolImmPtr &activate_left, const StringImmPtr &round_mode, const Int64ImmPtr &scale_alg,
  const Int64ImmPtr &dst_type, const FP32ImmPtr &dst_type_max) {
  auto outputs = InferOutput<4>(prim::kPrimNpuSwigluBackwardMxQuantWithDualAxis, x, y_grad, group_index, activate_left,
                                round_mode, scale_alg, dst_type, dst_type_max);
  static const bool available = dynamic_mx_quant_utils::IsAclnnApiAvailable("aclnnSwigluBackwardMxQuantWithDualAxis");
  if (!available) {
    MS_LOG(EXCEPTION) << "The current CANN version does not support aclnnSwigluBackwardMxQuantWithDualAxis.";
  }
  const auto left = GetValue<bool>(activate_left);
  const auto mode = GetValue<std::string>(round_mode);
  const auto alg = GetValue<int64_t>(scale_alg);
  const auto dtype = dynamic_mx_quant_utils::ConvertDstType(GetValue<int64_t>(dst_type));
  const auto acl_dtype = static_cast<int64_t>(dtype);
  const auto max_value = ops::GetDoubleValueFromScalar(dst_type_max);

  TensorToDevice(x, y_grad, group_index);
  TensorMalloc(outputs);
  const device::ascend::AclTensorWrapper y1 = {std::get<0>(outputs), dtype};
  const device::ascend::AclTensorWrapper scale1 = {std::get<1>(outputs), ACL_FLOAT8_E8M0};
  const device::ascend::AclTensorWrapper y2 = {std::get<2>(outputs), dtype};
  const device::ascend::AclTensorWrapper scale2 = {std::get<3>(outputs), ACL_FLOAT8_E8M0};
  DISPATCH_ACLNN(aclnnSwigluBackwardMxQuantWithDualAxis, x, y_grad, group_index, left, mode, alg, acl_dtype, max_value,
                 y1, scale1, y2, scale2);
  return outputs;
}
}  // namespace mindspore::kernel::pyboost
