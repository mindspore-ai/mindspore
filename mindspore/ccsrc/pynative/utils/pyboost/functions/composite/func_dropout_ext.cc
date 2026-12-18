/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "include/pynative/utils/pyboost/functions/composite/func_dropout_ext.h"

#include <algorithm>
#include <vector>

#include "include/pynative/utils/pyboost/functions/auto_generate/functions.h"
#include "include/pynative/utils/pyboost/functions/composite/empty_like.h"
#include "mindspore/ops/ops_utils/op_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr func_dropout_ext(const mindspore::tensor::TensorPtr &input, const mindspore::FP32ImmPtr &p,
                                   const mindspore::BoolImmPtr &training, const mindspore::BoolImmPtr &inplace,
                                   const std::optional<random::GeneratorPtr> &generator) {
  auto p_value = ops::GetDoubleValueFromScalar(p);
  if (p_value < 0 || p_value > 1) {
    MS_EXCEPTION(ValueError) << "For FuncDropoutExt, 'p' must be in [0, 1], but got " << p_value;
  }

  auto training_ = training->value();
  auto inplace_ = inplace->value();
  auto input_shape = input->shape();
  if (p_value == 0 || !training_ ||
      std::any_of(input_shape.begin(), input_shape.end(), [](const auto &dim) { return dim == 0; })) {
    return input;
  }

  if (p_value == 1) {
    auto input_typeid = input->Dtype()->type_id();
    auto zeros_shape = MakeValue<std::vector<int64_t>>(input_shape)->cast<ValueTuplePtr>();
    auto zeros_tensor =
      zeros(zeros_shape, std::make_shared<Int64Imm>(static_cast<int64_t>(input_typeid)), std::nullopt);
    if (inplace_) {
      return inplace_mul(input, zeros_tensor);
    }
    return mul(input, zeros_tensor);
  }

  if (inplace_) {
    auto noise = empty_like(input, std::nullopt, std::nullopt);
    auto keep_prob = std::make_shared<FP32Imm>(static_cast<float>(1 - p_value));
    auto sampled_noise = inplace_bernoulli_scalar(noise, keep_prob, generator);
    auto scaled_noise = inplace_divs(sampled_noise, std::make_shared<FP64Imm>(1.0 - p_value));
    return inplace_mul(input, scaled_noise);
  }
  auto results = dropout_ext(input, p, generator);
  return std::get<0>(results);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
