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

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_grouped_matmul_add.h"

#include <memory>
#include <string>

#include "include/pynative/utils/pyboost/functions/auto_generate/functions.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"
#include "utils/ms_context.h"

namespace mindspore::kernel::pyboost {
namespace {
bool NpuGroupedMatmulAddAclnnAvailable(const char *execute, const char *workspace) {
  return device::ascend::GetOpApiFunc(execute) != nullptr && device::ascend::GetOpApiFunc(workspace) != nullptr;
}

bool NpuGroupedMatmulAddIsAclnnOnlySoc() {
  const auto soc_version = MsContext::GetInstance()->ascend_soc_version();
  return soc_version.find("ascend950") != std::string::npos;
}
}  // namespace

tensor::TensorPtr NpuGroupedMatmulAddAscendCustomize(const tensor::TensorPtr &self, const tensor::TensorPtr &x,
                                                     const tensor::TensorPtr &weight,
                                                     const tensor::TensorPtr &group_list, const BoolImmPtr &transpose_x,
                                                     const BoolImmPtr &transpose_weight, const Int64ImmPtr &group_type,
                                                     const Int64ImmPtr &group_list_type) {
  const auto transpose_x_value = GetValue<bool>(transpose_x);
  const auto transpose_weight_value = GetValue<bool>(transpose_weight);
  const auto group_type_value = GetValue<int64_t>(group_type);
  const auto group_list_type_value = GetValue<int64_t>(group_list_type);
  (void)InferOutput<1>(prim::kPrimNpuGroupedMatmulAdd, self, x, weight, group_list, transpose_x, transpose_weight,
                       group_type, group_list_type);
  TensorToDevice(self, x, weight, group_list);
  static const bool has_v2 =
    NpuGroupedMatmulAddAclnnAvailable("aclnnGroupedMatmulAddV2", "aclnnGroupedMatmulAddV2GetWorkspaceSize");
  if (has_v2 && NpuGroupedMatmulAddIsAclnnOnlySoc()) {
    DISPATCH_ACLNN(aclnnGroupedMatmulAddV2, x, weight, group_list, self, transpose_x_value, transpose_weight_value,
                   group_type_value, group_list_type_value);
  } else {
    DISPATCH_ACLNN(aclnnGroupedMatmulAdd, x, weight, group_list, self, transpose_x_value, transpose_weight_value,
                   group_type_value);
  }
  return self;
}
}  // namespace mindspore::kernel::pyboost
