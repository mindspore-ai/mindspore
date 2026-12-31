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

#include "infer/ops_func_impl/npu_dynamic_quant.h"
#include <memory>
#include <optional>
#include <string>
#include "abstract/dshape.h"
#include "ir/tensor.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "ops_utils/op_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"
#include "utils/shape_utils.h"

namespace mindspore::ops {
namespace {
constexpr size_t kDstIndex = 3;
constexpr size_t kModeIndex = 4;
constexpr int64_t kValuesPerWord = 8;

ShapeArray QuantShapes(const ShapeVector &input, const ValuePtr &dst, const ValuePtr &mode) {
  if (IsDynamicRank(input)) {
    return {input, input};
  }
  if (input.size() < 2) {
    MS_LOG(EXCEPTION) << "For 'NpuDynamicQuant', input rank must be greater than 1.";
  }
  auto y = input;
  const auto dtype = GetScalarValue<int64_t>(dst);
  if (!dtype.has_value()) {
    y.back() = abstract::Shape::kShapeDimAny;
  } else if (dtype.value() == kNumberTypeInt4 && y.back() >= 0) {
    if (y.back() % kValuesPerWord != 0) {
      MS_LOG(EXCEPTION) << "For 'NpuDynamicQuant', the last dimension must be divisible by 8 for int4.";
    }
    y.back() /= kValuesPerWord;
  }

  const auto quant_mode = GetScalarValue<std::string>(mode);
  if (!quant_mode.has_value()) {
    return {y, {abstract::Shape::kShapeRankAny}};
  }
  if (quant_mode.value() == "pertensor") {
    return {y, {1}};
  }
  ShapeVector scale(input.begin(), input.end() - 1);
  if (quant_mode.value() == "perchannel") {
    scale.back() = input.back();
  }
  return {y, scale};
}

TypePtr QuantStorageType(const ValuePtr &dst) {
  const auto type = static_cast<TypeId>(GetValue<int64_t>(dst));
  switch (type) {
    case kNumberTypeInt4:
      return kInt32;
    case kNumberTypeHiFloat8:
      return kUInt8;
    case kNumberTypeInt8:
    case kNumberTypeFloat8E4M3FN:
    case kNumberTypeFloat8E5M2:
      return TypeIdToType(type);
    default:
      MS_LOG(EXCEPTION) << "For 'NpuDynamicQuant', unsupported dst_type: " << type;
  }
}
}  // namespace

BaseShapePtr NpuDynamicQuantFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                 const std::vector<AbstractBasePtr> &input_args) const {
  const auto shapes = QuantShapes(input_args[0]->GetShape()->GetShapeVector(), input_args[kDstIndex]->GetValue(),
                                  input_args[kModeIndex]->GetValue());
  return std::make_shared<abstract::TupleShape>(std::vector<BaseShapePtr>{
    std::make_shared<abstract::Shape>(shapes[0]), std::make_shared<abstract::Shape>(shapes[1])});
}

TypePtr NpuDynamicQuantFuncImpl::InferType(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) const {
  auto output = QuantStorageType(input_args[kDstIndex]->GetValue());
  return std::make_shared<Tuple>(
    TypePtrList{std::make_shared<TensorType>(output), std::make_shared<TensorType>(kFloat32)});
}

ShapeArray NpuDynamicQuantFuncImpl::InferShape(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  const auto input = input_values[0]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(input);
  return QuantShapes(input->shape(), input_values[kDstIndex], input_values[kModeIndex]);
}

TypePtrList NpuDynamicQuantFuncImpl::InferType(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  return {QuantStorageType(input_values[kDstIndex]), kFloat32};
}
REGISTER_SIMPLE_INFER(kNameNpuDynamicQuant, NpuDynamicQuantFuncImpl);
}  // namespace mindspore::ops
