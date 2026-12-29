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

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_dynamic_mx_quant_with_dual_axis.h"
#include <mutex>
#include <string>
#include "include/pynative/utils/pyboost/infer_output.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/aclnn_tensor_wrapper.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/dynamic_mx_quant_utils.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "ops_utils/op_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"

namespace mindspore::kernel::pyboost {
NpuDynamicMxQuantWithDualAxisOutputs NpuDynamicMxQuantWithDualAxisAscendCustomize(
  const tensor::TensorPtr &input, const StringImmPtr &round_mode, const Int64ImmPtr &dst_type,
  const Int64ImmPtr &scale_alg, const std::optional<FP32ImmPtr> &dst_type_max) {
  auto outputs =
    InferOutput<4>(prim::kPrimNpuDynamicMxQuantWithDualAxis, input, round_mode, dst_type, scale_alg, dst_type_max);
  const auto mode = GetValue<std::string>(round_mode);
  const auto dtype = dynamic_mx_quant_utils::ConvertDstType(GetValue<int64_t>(dst_type));
  const auto dtype_id = static_cast<int64_t>(dtype);
  const auto algorithm = GetValue<int64_t>(scale_alg);
  const double maximum = dst_type_max ? ops::GetDoubleValueFromScalar(*dst_type_max) : 0.0;
  TensorToDevice(input);
  TensorMalloc(outputs);
  const device::ascend::AclTensorWrapper y1 = {std::get<0>(outputs), dtype};
  const device::ascend::AclTensorWrapper mxscale1 = {std::get<1>(outputs), ACL_FLOAT8_E8M0};
  const device::ascend::AclTensorWrapper y2 = {std::get<2>(outputs), dtype};
  const device::ascend::AclTensorWrapper mxscale2 = {std::get<3>(outputs), ACL_FLOAT8_E8M0};

  static const bool has_v2 = dynamic_mx_quant_utils::IsAclnnApiAvailable("aclnnDynamicMxQuantWithDualAxisV2");
  if (has_v2) {
    DISPATCH_ACLNN(aclnnDynamicMxQuantWithDualAxisV2, input, mode, dtype_id, algorithm, maximum, y1, mxscale1, y2,
                   mxscale2);
  } else {
    if (dst_type_max.has_value()) {
      static std::once_flag warn;
      std::call_once(
        warn, []() { MS_LOG(WARNING) << "This version of aclnnDynamicMxQuantWithDualAxis ignores dst_type_max."; });
    }
    DISPATCH_ACLNN(aclnnDynamicMxQuantWithDualAxis, input, mode, dtype_id, algorithm, y1, mxscale1, y2, mxscale2);
  }
  return outputs;
}
}  // namespace mindspore::kernel::pyboost
