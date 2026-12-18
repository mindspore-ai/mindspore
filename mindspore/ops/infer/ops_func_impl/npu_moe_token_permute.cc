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

#include "infer/ops_func_impl/npu_moe_token_permute.h"
#include <algorithm>
#include <numeric>
#include <string>
#include "utils/check_convert_utils.h"
#include "utils/ms_context.h"
#include "mindspore/ops/ops_utils/op_utils.h"

namespace mindspore::ops {
namespace {
constexpr int64_t kExpectedTokensRank = 2;
constexpr int64_t kMinIndicesRank = 1;
constexpr int64_t kMaxIndicesRank = 2;

int64_t ShapeSize(const ShapeVector &shape) {
  return std::accumulate(shape.begin(), shape.end(), int64_t{1},
                         [](int64_t product, int64_t dim) { return product * dim; });
}
}  // namespace

ShapeArray NpuMoeTokenPermuteFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                  const InferInfoPtrList &input_infos) const {
  const auto &tokens_shape = input_infos[kIndex0]->GetShape();
  const auto &indices_shape = input_infos[kIndex1]->GetShape();
  const auto &num_out_tokens_info = input_infos[kIndex2];
  const auto &padded_mode_info = input_infos[kIndex3];

  const auto padded_mode = padded_mode_info->GetScalarValue<bool>();
  if (padded_mode.has_value() && padded_mode.value()) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', padded_mode=True is not supported.";
  }

  ShapeVector permuted_tokens_shape = {abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny};
  ShapeVector sorted_indices_shape = {abstract::Shape::kShapeDimAny};

  if (!IsDynamic(tokens_shape)) {
    const auto tokens_rank = SizeToLong(tokens_shape.size());
    if (tokens_rank != kExpectedTokensRank) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', input 'tokens' should be 2 dimensional, but got "
                               << tokens_rank << "-dimensional.";
    }
    permuted_tokens_shape[kIndex1] = tokens_shape[kIndex1];
  }

  if (!IsDynamic(indices_shape)) {
    const auto indices_rank = SizeToLong(indices_shape.size());
    if (indices_rank < kMinIndicesRank || indices_rank > kMaxIndicesRank) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', input 'indices' should be 1-D or 2-D, but got "
                               << indices_rank << "-dimensional.";
    }
    const auto flatten_size = ShapeSize(indices_shape);
    int64_t num_out_tokens = 0;
    if (!num_out_tokens_info->IsNone()) {
      const auto num_out_tokens_opt = num_out_tokens_info->GetScalarValue<int64_t>();
      if (!num_out_tokens_opt.has_value()) {
        sorted_indices_shape[kIndex0] = flatten_size;
        return {permuted_tokens_shape, sorted_indices_shape};
      }
      num_out_tokens = num_out_tokens_opt.value();
    }
    const auto actual_num_out_tokens =
      num_out_tokens > 0 ? std::min(num_out_tokens, flatten_size) : num_out_tokens + flatten_size;
    if (actual_num_out_tokens < 0) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', 'num_out_tokens' " << num_out_tokens
                               << " is less than the negated flattened indices size " << flatten_size << ".";
    }
    permuted_tokens_shape[kIndex0] = actual_num_out_tokens;
    sorted_indices_shape[kIndex0] = flatten_size;
  }
  return {permuted_tokens_shape, sorted_indices_shape};
}

std::vector<TypeId> NpuMoeTokenPermuteFuncImpl::InferType(const PrimitivePtr &primitive,
                                                          const InferInfoPtrList &input_infos) const {
  const auto tokens_type = input_infos[kIndex0]->GetType();
  if (tokens_type != kNumberTypeFloat16 && tokens_type != kNumberTypeBFloat16 && tokens_type != kNumberTypeFloat32 &&
      tokens_type != kNumberTypeInt8) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                            << "', input 'tokens' should be float16, bfloat16, float32 or int8, but got "
                            << TypeIdToString(tokens_type) << ".";
  }
  if (tokens_type == kNumberTypeInt8) {
    const auto soc_version = MsContext::GetInstance()->ascend_soc_version();
    if (soc_version.find("ascend950") == std::string::npos) {
      MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                              << "', int8 tokens are supported only on Ascend 950 products, but current "
                                 "soc version is '"
                              << soc_version << "'.";
    }
  }
  const auto indices_type = input_infos[kIndex1]->GetType();
  if (indices_type != kNumberTypeInt32 && indices_type != kNumberTypeInt64) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                            << "', input 'indices' dtype is invalid, should be int32 or int64, but got "
                            << TypeIdToString(indices_type) << ".";
  }
  return {tokens_type, kNumberTypeInt32};
}
}  // namespace mindspore::ops
