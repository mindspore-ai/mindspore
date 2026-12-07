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

#include "infer/ops_func_impl/npu_moe_token_unpermute_grad.h"
#include <vector>
#include "mindspore/ops/ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore::ops {
namespace {
constexpr int64_t kNpuMoeTokenUnpermuteGradRank2D = 2;
constexpr int64_t kNpuMoeTokenUnpermuteGradRank1D = 1;

bool IsNpuMoeTokenUnpermuteGradSupportedFloat(TypeId type_id) {
  return type_id == kNumberTypeFloat16 || type_id == kNumberTypeBFloat16 || type_id == kNumberTypeFloat32;
}
}  // namespace

ShapeArray NpuMoeTokenUnpermuteGradFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                        const InferInfoPtrList &input_infos) const {
  const auto &permuted_tokens_shape = input_infos[kIndex0]->GetShape();
  const auto &grad_unpermuted_shape = input_infos[kIndex1]->GetShape();
  const auto &sorted_indices_shape = input_infos[kIndex2]->GetShape();
  const auto &probs_info = input_infos[kIndex3];
  const auto &padded_mode_info = input_infos[kIndex4];

  const auto padded_mode = padded_mode_info->GetScalarValue<bool>();
  if (padded_mode.has_value() && padded_mode.value()) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', padded_mode=True is not supported.";
  }

  if (!IsDynamicRank(permuted_tokens_shape)) {
    const auto pt_rank = SizeToLong(permuted_tokens_shape.size());
    if (pt_rank != kNpuMoeTokenUnpermuteGradRank2D) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', permuted_tokens should be 2D (got " << pt_rank
                               << "D).";
    }
  }
  if (!IsDynamicRank(grad_unpermuted_shape)) {
    const auto dy_rank = SizeToLong(grad_unpermuted_shape.size());
    if (dy_rank != kNpuMoeTokenUnpermuteGradRank2D) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', grad_unpermuted_tokens should be 2D (got "
                               << dy_rank << "D).";
    }
  }
  if (!IsDynamicRank(sorted_indices_shape)) {
    const auto si_rank = SizeToLong(sorted_indices_shape.size());
    if (si_rank != kNpuMoeTokenUnpermuteGradRank1D) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', sorted_indices should be 1D (got " << si_rank
                               << "D).";
    }
  }

  ShapeVector grad_probs_shape = {};
  if (!probs_info->IsNone()) {
    grad_probs_shape = probs_info->GetShape();
    if (!IsDynamicRank(grad_probs_shape)) {
      const auto probs_rank = SizeToLong(grad_probs_shape.size());
      if (probs_rank != kNpuMoeTokenUnpermuteGradRank2D) {
        MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                                 << "', the dims of input 'probs' should be 2 dimensional, but got " << probs_rank
                                 << "-dimensional.";
      }
    }
  }
  return {permuted_tokens_shape, grad_probs_shape};
}

std::vector<TypeId> NpuMoeTokenUnpermuteGradFuncImpl::InferType(const PrimitivePtr &primitive,
                                                                const InferInfoPtrList &input_infos) const {
  const auto permuted_tokens_type = input_infos[kIndex0]->GetType();
  if (!IsNpuMoeTokenUnpermuteGradSupportedFloat(permuted_tokens_type)) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                            << "', input 'permuted_tokens' should be float16, bfloat16 or float32, but got "
                            << TypeIdToString(permuted_tokens_type) << ".";
  }
  const auto grad_unpermuted_type = input_infos[kIndex1]->GetType();
  if (!IsNpuMoeTokenUnpermuteGradSupportedFloat(grad_unpermuted_type)) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                            << "', input 'grad_unpermuted_tokens' should be float16, bfloat16 or float32, but got "
                            << TypeIdToString(grad_unpermuted_type) << ".";
  }
  const auto sorted_indices_type = input_infos[kIndex2]->GetType();
  if (sorted_indices_type != kNumberTypeInt32) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                            << "', input 'sorted_indices' dtype should be int32, but got "
                            << TypeIdToString(sorted_indices_type) << ".";
  }
  const auto &probs_info = input_infos[kIndex3];
  TypeId grad_probs_type = grad_unpermuted_type;
  if (!probs_info->IsNone()) {
    grad_probs_type = probs_info->GetType();
    if (!IsNpuMoeTokenUnpermuteGradSupportedFloat(grad_probs_type)) {
      MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                              << "', input 'probs' should be float16, bfloat16 or float32, but got "
                              << TypeIdToString(grad_probs_type) << ".";
    }
  }
  return {permuted_tokens_type, grad_probs_type};
}
}  // namespace mindspore::ops
