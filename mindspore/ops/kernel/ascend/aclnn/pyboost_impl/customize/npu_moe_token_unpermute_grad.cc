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

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_moe_token_unpermute_grad.h"
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>
#include "include/pynative/utils/pyboost/infer_output.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "include/utils/utils.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "plugin/ascend/res_manager/stream_manager/ascend_stream_manager.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"
#include "utils/ms_context.h"

namespace mindspore::kernel::pyboost {
std::tuple<tensor::TensorPtr, tensor::TensorPtr> NpuMoeTokenUnpermuteGradAscendCustomize(
  const tensor::TensorPtr &permuted_tokens, const tensor::TensorPtr &grad_unpermuted_tokens,
  const tensor::TensorPtr &sorted_indices, const std::optional<tensor::TensorPtr> &probs, const BoolImmPtr &padded_mode,
  const std::optional<ValueTuplePtr> &restore_shape) {
  auto outputs = InferOutput<2>(prim::kPrimNpuMoeTokenUnpermuteGrad, permuted_tokens, grad_unpermuted_tokens,
                                sorted_indices, probs, padded_mode, restore_shape);
  const auto padded_mode_imm = GetValue<bool>(padded_mode);
  std::vector<int64_t> restore_shape_val = {1};
  if (restore_shape.has_value()) {
    restore_shape_val = ConvertValueTupleToVector<int64_t>(restore_shape.value());
  }

  const bool has_probs = probs.has_value();
  const auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  const bool is_ascend950 = ms_context->ascend_soc_version().find("ascend950") != std::string::npos;
  const bool need_permuted_tokens = has_probs || is_ascend950;
  if (need_permuted_tokens) {
    TensorToDevice(permuted_tokens, grad_unpermuted_tokens, sorted_indices, probs);
    TensorMalloc(outputs);
    DISPATCH_ACLNN(aclnnMoeTokenUnpermuteGrad, permuted_tokens, grad_unpermuted_tokens, sorted_indices, probs,
                   padded_mode_imm, restore_shape_val, std::get<0>(outputs), std::get<1>(outputs));
  } else {
    TensorToDevice(grad_unpermuted_tokens, sorted_indices, probs);
    TensorMalloc(outputs);
    DISPATCH_ACLNN(aclnnMoeTokenUnpermuteGrad, nullptr, grad_unpermuted_tokens, sorted_indices, probs, padded_mode_imm,
                   restore_shape_val, std::get<0>(outputs), std::get<1>(outputs));
  }
  return outputs;
}
}  // namespace mindspore::kernel::pyboost
