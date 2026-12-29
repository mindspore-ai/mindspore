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

#include "infer/ops_func_impl/npu_dynamic_mx_quant.h"
#include <algorithm>
#include <memory>
#include <optional>
#include "abstract/dshape.h"
#include "ir/tensor.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "ops_utils/op_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"
#include "utils/shape_utils.h"

namespace mindspore::ops {
namespace {
constexpr size_t kDstTypeIndex = 3;
constexpr int64_t kPairSize = 2;
constexpr int64_t kFp4E2M1 = 296;
constexpr int64_t kFp4E1M2 = 297;

TypePtr QuantizedType(const std::optional<int64_t> &dst_type) {
  if (!dst_type.has_value()) {
    return kTypeAny;
  }
  switch (dst_type.value()) {
    case 23:
    case 291:
      return kFloat8E5M2;
    case 24:
    case 292:
      return kFloat8E4M3FN;
    case kFp4E2M1:
    case kFp4E1M2:
      return kUInt8;
    default:
      MS_LOG(EXCEPTION) << "For 'npu_dynamic_mx_quant', unsupported dst_type " << dst_type.value() << ".";
  }
  return nullptr;
}

ShapeVector QuantizedShape(ShapeVector shape, const std::optional<int64_t> &dst_type) {
  if (!dst_type.has_value()) {
    shape.back() = abstract::Shape::kShapeDimAny;
  } else if ((dst_type == kFp4E2M1 || dst_type == kFp4E1M2) && shape.back() >= 0) {
    if (shape.back() % kPairSize != 0) {
      MS_LOG(EXCEPTION) << "For 'npu_dynamic_mx_quant', the last dimension must be even for FP4.";
    }
    shape.back() /= kPairSize;
  }
  return shape;
}

ShapeArray OutputShapes(const ShapeVector &input, const std::optional<int64_t> &axis,
                        const std::optional<int64_t> &dst_type, const std::optional<int64_t> &block_size) {
  constexpr int64_t kMinBlock = 32;
  constexpr int64_t kMaxBlock = 1024;
  if (block_size && (*block_size <= 0 || *block_size > kMaxBlock || *block_size % kMinBlock != 0)) {
    MS_LOG(EXCEPTION) << "For 'npu_dynamic_mx_quant', block_size must be a multiple of 32 in [32, 1024].";
  }
  if (IsDynamicRank(input)) {
    return {input, input};
  }
  const auto rank = SizeToLong(input.size());
  if (input.empty() || (axis && (*axis < -rank || *axis >= rank))) {
    MS_LOG(EXCEPTION) << "For 'npu_dynamic_mx_quant', axis is outside the input rank.";
  }
  auto scale = input;
  if (axis.has_value()) {
    auto &dim = scale[LongToSize(*axis < 0 ? *axis + rank : *axis)];
    if (dim >= 0 && block_size.has_value()) {
      const int64_t divisor = *block_size * kPairSize;
      dim = dim / divisor + static_cast<int64_t>(dim % divisor != 0);
    } else {
      dim = abstract::Shape::kShapeDimAny;
    }
  } else {
    scale.assign(input.size(), abstract::Shape::kShapeDimAny);
  }
  scale.push_back(kPairSize);
  return {QuantizedShape(input, dst_type), scale};
}
}  // namespace

BaseShapePtr NpuDynamicMxQuantFuncImpl::InferShape(const PrimitivePtr &,
                                                   const std::vector<AbstractBasePtr> &input_args) const {
  const auto shapes = OutputShapes(
    input_args[0]->GetShape()->GetShapeVector(), GetScalarValue<int64_t>(input_args[1]->GetValue()),
    GetScalarValue<int64_t>(input_args[kDstTypeIndex]->GetValue()), GetScalarValue<int64_t>(input_args[4]->GetValue()));
  std::vector<BaseShapePtr> outputs(shapes.size());
  std::transform(shapes.begin(), shapes.end(), outputs.begin(),
                 [](const ShapeVector &shape) { return std::make_shared<abstract::Shape>(shape); });
  return std::make_shared<abstract::TupleShape>(outputs);
}

TypePtr NpuDynamicMxQuantFuncImpl::InferType(const PrimitivePtr &,
                                             const std::vector<AbstractBasePtr> &input_args) const {
  auto y = std::make_shared<TensorType>(QuantizedType(GetScalarValue<int64_t>(input_args[kDstTypeIndex]->GetValue())));
  auto scale = std::make_shared<TensorType>(kUInt8);
  return std::make_shared<Tuple>(TypePtrList{y, scale});
}

ShapeArray NpuDynamicMxQuantFuncImpl::InferShape(const PrimitivePtr &, const ValuePtrList &input_values) const {
  const auto input = input_values[0]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(input);
  return OutputShapes(input->shape(), GetScalarValue<int64_t>(input_values[1]),
                      GetScalarValue<int64_t>(input_values[kDstTypeIndex]), GetScalarValue<int64_t>(input_values[4]));
}

TypePtrList NpuDynamicMxQuantFuncImpl::InferType(const PrimitivePtr &, const ValuePtrList &input_values) const {
  auto y = QuantizedType(GetScalarValue<int64_t>(input_values[kDstTypeIndex]));
  return {y, kUInt8};
}
REGISTER_SIMPLE_INFER(kNameNpuDynamicMxQuant, NpuDynamicMxQuantFuncImpl);
}  // namespace mindspore::ops
