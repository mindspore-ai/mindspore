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

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_dynamic_mx_quant.h"
#include <string>
#include "include/pynative/utils/pyboost/infer_output.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/aclnn_tensor_wrapper.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/dynamic_mx_quant_utils.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "ops_utils/op_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"

namespace mindspore::kernel::pyboost {
NpuDynamicMxQuantOutputs NpuDynamicMxQuantAscendCustomize(const tensor::TensorPtr &input, const Int64ImmPtr &axis,
                                                          const StringImmPtr &round_mode, const Int64ImmPtr &dst_type,
                                                          const Int64ImmPtr &block_size,
                                                          const std::optional<Int64ImmPtr> &scale_alg,
                                                          const FP32ImmPtr &dst_type_max,
                                                          const FP32ImmPtr &max_low_bound) {
  auto outputs = InferOutput<2>(prim::kPrimNpuDynamicMxQuant, input, axis, round_mode, dst_type, block_size, scale_alg,
                                dst_type_max, max_low_bound);
  const auto mode = GetValue<std::string>(round_mode);
  const auto dtype = dynamic_mx_quant_utils::ConvertDstType(GetValue<int64_t>(dst_type));
  const auto dtype_id = static_cast<int64_t>(dtype);
  const auto algorithm = scale_alg ? GetValue<int64_t>(*scale_alg) : 0;
  const auto axis_value = GetValue<int64_t>(axis);
  const auto block = GetValue<int64_t>(block_size);
  const auto maximum = ops::GetDoubleValueFromScalar(dst_type_max);
  const auto lower_bound = ops::GetDoubleValueFromScalar(max_low_bound);
  TensorToDevice(input);
  TensorMalloc(outputs);
  const device::ascend::AclTensorWrapper y = {std::get<0>(outputs), dtype};
  const device::ascend::AclTensorWrapper mxscale = {std::get<1>(outputs), ACL_FLOAT8_E8M0};

  static const bool has_v3 = dynamic_mx_quant_utils::IsAclnnApiAvailable("aclnnDynamicMxQuantV3");
  static const bool has_v2 = dynamic_mx_quant_utils::IsAclnnApiAvailable("aclnnDynamicMxQuantV2");
  if (has_v3) {
    DISPATCH_ACLNN(aclnnDynamicMxQuantV3, input, axis_value, mode, dtype_id, block, algorithm, maximum, lower_bound, y,
                   mxscale);
  } else if (has_v2) {
    DISPATCH_ACLNN(aclnnDynamicMxQuantV2, input, axis_value, mode, dtype_id, block, algorithm, maximum, y, mxscale);
  } else {
    DISPATCH_ACLNN(aclnnDynamicMxQuant, input, axis_value, mode, dtype_id, block, algorithm, y, mxscale);
  }
  return outputs;
}
}  // namespace mindspore::kernel::pyboost
