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

#include "kernel/ascend/aclnn/pyboost_impl/customize/selu_grad.h"

#include "include/pynative/utils/pyboost/functions/auto_generate/functions.h"
#include "include/pynative/utils/pyboost/functions/auto_grad_guard.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_s.h"

namespace mindspore::kernel::pyboost {
tensor::TensorPtr SeluGradAscendCustomize(const tensor::TensorPtr &gradient, const tensor::TensorPtr &result) {
  auto output = InferOutput<1>(prim::kPrimSeluGrad, gradient, result);
  TensorToDevice(gradient, result);
  TensorMalloc(output);

  RequireGradGuard require_grad_guard(false);
  // aclnnSeluBackward requires tensors with rank at least one.
  const bool is_scalar = output->shape().empty();
  const auto acl_gradient = is_scalar ? reshape(gradient, {1}) : gradient;
  const auto acl_result = is_scalar ? reshape(result, {1}) : result;
  // Keep the inferred output shape and pass a view sharing its storage to ACLNN.
  const auto acl_output = is_scalar ? reshape(output, {1}) : output;
  DISPATCH_ACLNN(aclnnSeluBackward, acl_gradient, acl_result, acl_output);
  return output;
}
}  // namespace mindspore::kernel::pyboost
