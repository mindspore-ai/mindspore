/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "infer/ops_func_impl/layer_norm_ext.h"
#include <functional>
#include <algorithm>
#include <string>
#include "abstract/abstract_value.h"
#include "abstract/dshape.h"
#include "mindapi/base/shape_vector.h"
#include "mindapi/helper.h"
#include "utils/check_convert_utils.h"
#include "primitive/op_name.h"
#include "ops_utils/op_utils.h"
#include "utils/ms_context.h"
#include "utils/shape_utils.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "primitive/auto_generate/gen_ops_primitive_l.h"

namespace mindspore {
namespace ops {
BaseShapePtr LayerNormExtFuncImpl::InferShape(const PrimitivePtr &primitive,
                                              const std::vector<AbstractBasePtr> &input_args) const {
  auto op_name = primitive->name();
  constexpr int64_t input_num = 5;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, op_name);
  auto x_shape_ptr = input_args[kInputIndex0]->GetShape();
  auto gamma_shape_ptr = input_args[kInputIndex2]->GetShape();
  auto beta_shape_ptr = input_args[kInputIndex3]->GetShape();
  const auto &x_shape = x_shape_ptr->GetShapeVector();
  const auto &gamma_shape = gamma_shape_ptr->GetShapeVector();
  const auto &beta_shape = beta_shape_ptr->GetShapeVector();
  auto normalized_shape_opt = GetArrayValue<int64_t>(input_args[kInputIndex1]);

  if (IsDynamicRank(x_shape) || IsDynamicRank(gamma_shape) || IsDynamicRank(beta_shape) ||
      !normalized_shape_opt.has_value() || normalized_shape_opt.value().HasUnknownValue()) {
    auto any_shape =
      std::make_shared<abstract::TensorShape>(std::vector<int64_t>{abstract::TensorShape::kShapeRankAny});
    std::vector<BaseShapePtr> shapes_list = {any_shape, any_shape, any_shape};
    return std::make_shared<abstract::TupleShape>(shapes_list);
  }

  if (normalized_shape_opt.value().ToVector() != gamma_shape && !IsDynamicShape(gamma_shape)) {
    MS_LOG(EXCEPTION) << "For 'LayerNorm', the shape of gamma and beta must be equal to normalized_shape,"
                      << " but got gamma shape: " << gamma_shape << ", beta shape: " << beta_shape
                      << " ,normalized_shape: " << normalized_shape_opt.value().ToVector() << ".";
  }
  if (normalized_shape_opt.value().ToVector() != beta_shape && !IsDynamicShape(beta_shape)) {
    MS_LOG(EXCEPTION) << "For 'LayerNorm', the shape of gamma and beta must be equal to normalized_shape,"
                      << " but got gamma shape: " << gamma_shape << ", beta shape: " << beta_shape
                      << " ,normalized_shape: " << normalized_shape_opt.value().ToVector() << ".";
  }
  const auto norm_dim = gamma_shape.size();
  const auto input_dim = x_shape.size();
  MS_CHECK_VALUE(input_dim >= norm_dim,
                 CheckAndConvertUtils::FormatCommMsg(
                   "For 'LayerNorm', gamma or beta shape must match input shape, but got input shape: ", x_shape,
                   ", gamma shape: ", gamma_shape, ", beta shape: ", beta_shape, "."));
  const auto begin_axis = input_dim - norm_dim;
  for (size_t i = begin_axis; i < input_dim; ++i) {
    size_t gamma_beta_shape_dim = i - begin_axis;
    MS_CHECK_VALUE(x_shape[i] <= 0 || ((gamma_shape[gamma_beta_shape_dim] == x_shape[i]) &&
                                       (beta_shape[gamma_beta_shape_dim] == x_shape[i])),
                   CheckAndConvertUtils::FormatCommMsg(
                     "For 'LayerNorm', gamma or beta shape must match input shape, but got input shape: ", x_shape,
                     ", gamma shape: ", gamma_shape, ", beta shape: ", beta_shape, "."));
  }

  ShapeVector mean_shape;
  for (size_t i = 0; i < begin_axis; ++i) {
    (void)mean_shape.emplace_back(x_shape[i]);
  }
  for (size_t i = begin_axis; i < input_dim; ++i) {
    (void)mean_shape.emplace_back(1);
  }
  ShapeVector mean_out_shape = mean_shape;
  ShapeVector rstd_out_shape = mean_shape;

  std::vector<BaseShapePtr> shapes_list = {x_shape_ptr};
  (void)shapes_list.emplace_back(std::make_shared<abstract::Shape>(mean_out_shape));
  (void)shapes_list.emplace_back(std::make_shared<abstract::Shape>(rstd_out_shape));
  return std::make_shared<abstract::TupleShape>(shapes_list);
}

TypePtr LayerNormExtFuncImpl::InferType(const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) const {
  // outputs: output, mean_out, rstd_out
  const std::string op_name = primitive->name();
  constexpr int64_t input_num = 5;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, op_name);

  auto input_type = input_args[kInputIndex0]->GetType();
  std::vector<TypePtr> types_list;
  types_list = {input_type, kFloat32, kFloat32};
  return std::make_shared<Tuple>(types_list);
}

TypePtrList LayerNormExtFuncImpl::InferType(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  const auto &x_tensor = input_values[kInputIndex0]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(x_tensor);
  return {x_tensor->Dtype(), kFloat32, kFloat32};
}

ShapeArray LayerNormExtFuncImpl::InferShape(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  const auto &x_tensor = input_values[kInputIndex0]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(x_tensor);
  const auto normalized_shape_opt = GetArrayValue<int64_t>(input_values[kInputIndex1]);
  if (!normalized_shape_opt.has_value() || normalized_shape_opt.value().HasUnknownValue()) {
    ShapeVector dynamic_rank_shape{abstract::TensorShape::kShapeRankAny};
    return {dynamic_rank_shape, dynamic_rank_shape, dynamic_rank_shape};
  }
  const auto normalized_shape = normalized_shape_opt.value().ToVector();
  MS_CHECK_VALUE(!normalized_shape.empty(), "For 'LayerNorm', normalized_shape must contain at least one element.");
  const auto &x_shape = x_tensor->shape();
  for (const auto index : {kInputIndex2, kInputIndex3}) {
    if (input_values[index]->isa<None>()) {
      continue;
    }
    const auto &affine_tensor = input_values[index]->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(affine_tensor);
    MS_CHECK_VALUE(affine_tensor->shape() == normalized_shape,
                   CheckAndConvertUtils::FormatCommMsg("For 'LayerNorm', weight and bias must have normalized_shape: ",
                                                       normalized_shape, ", but got ", affine_tensor->shape(), "."));
  }
  MS_CHECK_VALUE(x_shape.size() >= normalized_shape.size(),
                 "For 'LayerNorm', normalized_shape must match a suffix of the input shape.");
  const auto begin_axis = x_shape.size() - normalized_shape.size();
  for (size_t i = 0; i < normalized_shape.size(); ++i) {
    MS_CHECK_VALUE(x_shape[begin_axis + i] == normalized_shape[i],
                   "For 'LayerNorm', normalized_shape must match a suffix of the input shape.");
  }
  ShapeVector stats_shape = x_shape;
  std::fill(stats_shape.begin() + begin_axis, stats_shape.end(), 1);
  // Older ACLNN versions require flat empty statistics, while Ascend950 uses the broadcast shape.
  const bool empty_batch =
    std::any_of(x_shape.begin(), x_shape.begin() + begin_axis, [](int64_t dim) { return dim == 0; });
  const auto &soc = MsContext::GetInstance()->ascend_soc_version();
  const bool is_ascend = MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET) == "Ascend";
  if (is_ascend && empty_batch && soc.find("ascend950") == std::string::npos &&
      soc.find("Ascend950") == std::string::npos) {
    stats_shape = {0};
  }
  return {x_shape, stats_shape, stats_shape};
}

REGISTER_SIMPLE_INFER(kNameLayerNormExt, LayerNormExtFuncImpl)
}  // namespace ops
}  // namespace mindspore
