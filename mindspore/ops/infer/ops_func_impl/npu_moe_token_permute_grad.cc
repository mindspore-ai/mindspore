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

#include "infer/ops_func_impl/npu_moe_token_permute_grad.h"
#include <string>
#include "utils/check_convert_utils.h"
#include "mindspore/ops/ops_utils/op_utils.h"

namespace mindspore::ops {
namespace {
constexpr int64_t kTokensRank = 2;
constexpr int64_t kGradRank = 2;
constexpr int64_t kGradMinIndicesRank = 1;
constexpr int64_t kGradMaxIndicesRank = 2;
constexpr int64_t kSortedIndicesRank = 1;
}  // namespace

ShapeArray NpuMoeTokenPermuteGradFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                      const InferInfoPtrList &input_infos) const {
  const auto &tokens_info = input_infos[kIndex0];
  const auto &grad_permuted_tokens_info = input_infos[kIndex1];
  const auto &indices_info = input_infos[kIndex2];
  const auto &sorted_indices_info = input_infos[kIndex3];
  const auto &padded_mode_info = input_infos[kIndex4];

  const auto padded_mode = padded_mode_info->GetScalarValue<bool>();
  if (padded_mode.has_value() && padded_mode.value()) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', padded_mode=True is not supported.";
  }

  const auto &tokens_shape = tokens_info->GetShape();
  const auto &grad_shape = grad_permuted_tokens_info->GetShape();
  const auto &indices_shape = indices_info->GetShape();
  const auto &sorted_indices_shape = sorted_indices_info->GetShape();

  ShapeVector output_shape = {abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny};

  if (!IsDynamic(tokens_shape)) {
    const auto tokens_rank = SizeToLong(tokens_shape.size());
    if (tokens_rank != kTokensRank) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', input 'tokens' should be 2 dimensional, but got "
                               << tokens_rank << "-dimensional.";
    }
    output_shape = tokens_shape;
  }

  if (!IsDynamic(grad_shape)) {
    const auto grad_rank = SizeToLong(grad_shape.size());
    if (grad_rank != kGradRank) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                               << "', input 'grad_permuted_tokens' should be 2 dimensional, but got " << grad_rank
                               << "-dimensional.";
    }
    if (!IsDynamic(tokens_shape) && grad_shape[kIndex1] != tokens_shape[kIndex1]) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                               << "', the second dimension of 'grad_permuted_tokens' should equal the second "
                                  "dimension of 'tokens'.";
    }
  }

  if (!IsDynamic(indices_shape)) {
    const auto indices_rank = SizeToLong(indices_shape.size());
    if (indices_rank != kGradMinIndicesRank && indices_rank != kGradMaxIndicesRank) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', input 'indices' should be 1-D or 2-D, but got "
                               << indices_rank << "-dimensional.";
    }
    if (indices_rank == kGradMaxIndicesRank) {
      CheckAndConvertUtils::CheckInteger("the second dimension of 'indices'", indices_shape[kIndex1], kGreaterEqual, 1,
                                         primitive->name());
    }
  }

  if (!IsDynamic(sorted_indices_shape)) {
    const auto sorted_rank = SizeToLong(sorted_indices_shape.size());
    if (sorted_rank != kSortedIndicesRank) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                               << "', input 'sorted_indices' should be 1 dimensional, but got " << sorted_rank
                               << "-dimensional.";
    }
  }

  return {output_shape};
}

std::vector<TypeId> NpuMoeTokenPermuteGradFuncImpl::InferType(const PrimitivePtr &primitive,
                                                              const InferInfoPtrList &input_infos) const {
  const auto tokens_type = input_infos[kIndex0]->GetType();
  if (tokens_type != kNumberTypeFloat16 && tokens_type != kNumberTypeBFloat16 && tokens_type != kNumberTypeFloat32) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                            << "', input 'tokens' should be float16, bfloat16 or float32, but got "
                            << TypeIdToString(tokens_type) << ".";
  }
  const auto grad_type = input_infos[kIndex1]->GetType();
  if (grad_type != tokens_type) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                            << "', 'grad_permuted_tokens' dtype should equal 'tokens' dtype, but got "
                            << TypeIdToString(grad_type) << " and " << TypeIdToString(tokens_type) << ".";
  }
  const auto indices_type = input_infos[kIndex2]->GetType();
  if (indices_type != kNumberTypeInt32 && indices_type != kNumberTypeInt64) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                            << "', input 'indices' dtype is invalid, should be int32 or int64, but got "
                            << TypeIdToString(indices_type) << ".";
  }
  const auto sorted_indices_type = input_infos[kIndex3]->GetType();
  if (sorted_indices_type != kNumberTypeInt32 && sorted_indices_type != kNumberTypeInt64) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                            << "', input 'sorted_indices' dtype is invalid, should be int32 or int64, but got "
                            << TypeIdToString(sorted_indices_type) << ".";
  }
  return {tokens_type};
}
}  // namespace mindspore::ops
