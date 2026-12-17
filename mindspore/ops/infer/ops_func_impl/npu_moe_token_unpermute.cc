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

#include "infer/ops_func_impl/npu_moe_token_unpermute.h"
#include <vector>
#include "mindspore/ops/ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore::ops {
namespace {
constexpr int64_t kNpuMoeTokenUnpermuteDefaultTopk = 1;
constexpr int64_t kNpuMoeTokenUnpermuteRank2D = 2;
constexpr int64_t kNpuMoeTokenUnpermuteRank1D = 1;

bool IsNpuMoeTokenUnpermuteSupportedFloat(TypeId type_id) {
  return type_id == kNumberTypeFloat16 || type_id == kNumberTypeBFloat16 || type_id == kNumberTypeFloat32;
}
}  // namespace

ShapeArray NpuMoeTokenUnpermuteFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                    const InferInfoPtrList &input_infos) const {
  const auto &permuted_tokens_shape = input_infos[kIndex0]->GetShape();
  const auto &sorted_indices_shape = input_infos[kIndex1]->GetShape();
  const auto &probs_info = input_infos[kIndex2];
  const auto &padded_mode_info = input_infos[kIndex3];

  const auto padded_mode = padded_mode_info->GetScalarValue<bool>();
  if (padded_mode.has_value() && padded_mode.value()) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', padded_mode=True is not supported.";
  }

  if (!probs_info->IsNone()) {
    const auto &probs_shape = probs_info->GetShape();
    if (!IsDynamicRank(probs_shape)) {
      const auto probs_rank = SizeToLong(probs_shape.size());
      if (probs_rank != kNpuMoeTokenUnpermuteRank2D) {
        MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                                 << "', the dims of input 'probs' should be 2 dimensional, but got " << probs_rank
                                 << "-dimensional.";
      }
    }
  }

  ShapeVector output_shape = {abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny};
  if (!IsDynamicRank(permuted_tokens_shape)) {
    const auto permuted_tokens_rank = SizeToLong(permuted_tokens_shape.size());
    if (permuted_tokens_rank != kNpuMoeTokenUnpermuteRank2D) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                               << "', the dims of input 'permuted_tokens' should be 2 dimensional, but got "
                               << permuted_tokens_rank << "-dimensional.";
    }
    output_shape[kIndex1] = permuted_tokens_shape[kIndex1];
  }

  if (!IsDynamicRank(sorted_indices_shape)) {
    const auto sorted_indices_rank = SizeToLong(sorted_indices_shape.size());
    if (sorted_indices_rank != kNpuMoeTokenUnpermuteRank1D) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                               << "', the dims of input 'sorted_indices' should be 1 dimensional, but got "
                               << sorted_indices_rank << "-dimensional.";
    }
  }

  int64_t topk = abstract::Shape::kShapeDimAny;
  if (probs_info->IsNone()) {
    topk = kNpuMoeTokenUnpermuteDefaultTopk;
  } else {
    const auto &probs_shape = probs_info->GetShape();
    if (!IsDynamicRank(probs_shape) && probs_shape[kIndex1] != abstract::Shape::kShapeDimAny) {
      topk = probs_shape[kIndex1];
      if (topk <= 0) {
        MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', the topk should be greater than zero, but got "
                                 << topk << ".";
      }
    }
  }

  if (!IsDynamicRank(sorted_indices_shape) && sorted_indices_shape[kIndex0] != abstract::Shape::kShapeDimAny &&
      topk != abstract::Shape::kShapeDimAny) {
    output_shape[kIndex0] = sorted_indices_shape[kIndex0] / topk;
  }
  return {output_shape};
}

std::vector<TypeId> NpuMoeTokenUnpermuteFuncImpl::InferType(const PrimitivePtr &primitive,
                                                            const InferInfoPtrList &input_infos) const {
  const auto permuted_tokens_type = input_infos[kIndex0]->GetType();
  if (!IsNpuMoeTokenUnpermuteSupportedFloat(permuted_tokens_type)) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                            << "', input 'permuted_tokens' should be float16, bfloat16 or float32, but got "
                            << TypeIdToString(permuted_tokens_type) << ".";
  }
  const auto sorted_indices_type = input_infos[kIndex1]->GetType();
  if (sorted_indices_type != kNumberTypeInt32) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                            << "', input 'sorted_indices' dtype should be int32, but got "
                            << TypeIdToString(sorted_indices_type) << ".";
  }
  const auto &probs_info = input_infos[kIndex2];
  if (!probs_info->IsNone()) {
    const auto probs_type = probs_info->GetType();
    if (!IsNpuMoeTokenUnpermuteSupportedFloat(probs_type)) {
      MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                              << "', input 'probs' should be float16, bfloat16 or float32, but got "
                              << TypeIdToString(probs_type) << ".";
    }
  }
  return {permuted_tokens_type};
}
}  // namespace mindspore::ops
