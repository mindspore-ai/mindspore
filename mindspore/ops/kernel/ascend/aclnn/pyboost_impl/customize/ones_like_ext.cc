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

#include "kernel/ascend/aclnn/pyboost_impl/customize/ones_like_ext.h"
#include <memory>
#include "plugin/ascend/res_manager/stream_manager/ascend_stream_manager.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_o.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr OnesLikeExtAscendCustomize(const TensorPtr &input_tensor, const std::optional<Int64ImmPtr> &dtype,
                                             const std::optional<Int64ImmPtr> &device) {
  auto output = InferOutput<1>(prim::kPrimOnesLikeExt, input_tensor, dtype, device);
  TensorMalloc(output);
  // Use scalar fill to avoid the AiCPU OnesLike fallback for int64 on Ascend.
  if (output->data_type() == kNumberTypeInt64) {
    ScalarPtr fill_value = std::make_shared<Int64Imm>(1);
    DISPATCH_ACLNN(aclnnInplaceFillScalar, output, fill_value);
  } else {
    DISPATCH_ACLNN(aclnnInplaceOne, output);
  }
  return output;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
