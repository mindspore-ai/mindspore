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

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_grouped_dynamic_mx_quant.h"
#include <string>
#include "include/pynative/utils/pyboost/infer_output.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/aclnn_tensor_wrapper.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/dynamic_mx_quant_utils.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "ops_utils/op_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"

namespace mindspore::kernel::pyboost {
NpuGroupedDynamicMxQuantOutputs NpuGroupedDynamicMxQuantAscendCustomize(
  const tensor::TensorPtr &x, const tensor::TensorPtr &group_index, const StringImmPtr &round_mode,
  const Int64ImmPtr &dst_type, const Int64ImmPtr &blocksize, const std::optional<Int64ImmPtr> &scale_alg,
  const std::optional<FP32ImmPtr> &dst_type_max) {
  auto outputs = InferOutput<2>(prim::kPrimNpuGroupedDynamicMxQuant, x, group_index, round_mode, dst_type, blocksize,
                                scale_alg, dst_type_max);
  const auto mode = GetValue<std::string>(round_mode);
  const auto dtype = dynamic_mx_quant_utils::ConvertDstType(GetValue<int64_t>(dst_type));
  const auto dtype_id = static_cast<int64_t>(dtype);
  const auto algorithm = scale_alg ? GetValue<int64_t>(*scale_alg) : 0;
  constexpr int64_t kBlockSize = 32;
  if (GetValue<int64_t>(blocksize) != kBlockSize) {
    MS_LOG(EXCEPTION) << "For 'npu_grouped_dynamic_mx_quant', blocksize must be 32.";
  }
  if (!scale_alg || algorithm < 0 || algorithm > 2) {
    MS_LOG(EXCEPTION) << "For 'npu_grouped_dynamic_mx_quant', scale_alg must be 0, 1 or 2.";
  }
  const double maximum = dst_type_max ? ops::GetDoubleValueFromScalar(*dst_type_max) : 0.0;
  TensorToDevice(x, group_index);
  TensorMalloc(outputs);
  const device::ascend::AclTensorWrapper y = {std::get<0>(outputs), dtype};
  const device::ascend::AclTensorWrapper mxscale = {std::get<1>(outputs), ACL_FLOAT8_E8M0};

  static const bool has_v2 = dynamic_mx_quant_utils::IsAclnnApiAvailable("aclnnGroupedDynamicMxQuantV2");
  if (has_v2) {
    DISPATCH_ACLNN(aclnnGroupedDynamicMxQuantV2, x, group_index, mode, dtype_id, kBlockSize, algorithm, maximum, y,
                   mxscale);
  } else {
    if (scale_alg || dst_type_max) {
      MS_LOG(EXCEPTION)
        << "For 'npu_grouped_dynamic_mx_quant', scale_alg and dst_type_max require aclnnGroupedDynamicMxQuantV2.";
    }
    DISPATCH_ACLNN(aclnnGroupedDynamicMxQuant, x, group_index, mode, dtype_id, kBlockSize, y, mxscale);
  }
  return outputs;
}
}  // namespace mindspore::kernel::pyboost
