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

#include "infer/ops_func_impl/npu_grouped_dynamic_mx_quant.h"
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
      MS_LOG(EXCEPTION) << "For 'npu_grouped_dynamic_mx_quant', unsupported dst_type " << dst_type.value() << ".";
  }
  return nullptr;
}

ShapeVector QuantizedShape(ShapeVector shape, const std::optional<int64_t> &dst_type) {
  if (!dst_type.has_value()) {
    shape.back() = abstract::Shape::kShapeDimAny;
  } else if ((dst_type == kFp4E2M1 || dst_type == kFp4E1M2) && shape.back() >= 0) {
    if (shape.back() % kPairSize != 0) {
      MS_LOG(EXCEPTION) << "For 'npu_grouped_dynamic_mx_quant', the last dimension must be even for FP4.";
    }
    shape.back() /= kPairSize;
  }
  return shape;
}

ShapeArray OutputShapes(const ShapeVector &input, const ShapeVector &groups, const std::optional<int64_t> &dst_type) {
  constexpr size_t kMatrixRank = 2;
  constexpr int64_t kElementsPerPair = 64;
  if ((!IsDynamicRank(input) && input.size() != kMatrixRank) || (!IsDynamicRank(groups) && groups.size() != 1)) {
    MS_LOG(EXCEPTION) << "For 'npu_grouped_dynamic_mx_quant', x must be a matrix and group_index a vector.";
  }
  auto shape = IsDynamicRank(input) ? ShapeVector(kMatrixRank, abstract::Shape::kShapeDimAny) : input;
  const auto scale_rows = shape[0] < 0 || IsDynamicRank(groups) || groups[0] < 0
                            ? abstract::Shape::kShapeDimAny
                            : shape[0] / kElementsPerPair + groups[0];
  return {QuantizedShape(shape, dst_type), {scale_rows, shape[1], kPairSize}};
}
}  // namespace

BaseShapePtr NpuGroupedDynamicMxQuantFuncImpl::InferShape(const PrimitivePtr &,
                                                          const std::vector<AbstractBasePtr> &input_args) const {
  const auto shapes =
    OutputShapes(input_args[0]->GetShape()->GetShapeVector(), input_args[1]->GetShape()->GetShapeVector(),
                 GetScalarValue<int64_t>(input_args[kDstTypeIndex]->GetValue()));
  std::vector<BaseShapePtr> outputs(shapes.size());
  std::transform(shapes.begin(), shapes.end(), outputs.begin(),
                 [](const ShapeVector &shape) { return std::make_shared<abstract::Shape>(shape); });
  return std::make_shared<abstract::TupleShape>(outputs);
}

TypePtr NpuGroupedDynamicMxQuantFuncImpl::InferType(const PrimitivePtr &,
                                                    const std::vector<AbstractBasePtr> &input_args) const {
  auto y = std::make_shared<TensorType>(QuantizedType(GetScalarValue<int64_t>(input_args[kDstTypeIndex]->GetValue())));
  auto scale = std::make_shared<TensorType>(kUInt8);
  return std::make_shared<Tuple>(TypePtrList{y, scale});
}

ShapeArray NpuGroupedDynamicMxQuantFuncImpl::InferShape(const PrimitivePtr &, const ValuePtrList &input_values) const {
  const auto input = input_values[0]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(input);
  const auto group_index = input_values[1]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(group_index);
  return OutputShapes(input->shape(), group_index->shape(), GetScalarValue<int64_t>(input_values[kDstTypeIndex]));
}

TypePtrList NpuGroupedDynamicMxQuantFuncImpl::InferType(const PrimitivePtr &, const ValuePtrList &input_values) const {
  auto y = QuantizedType(GetScalarValue<int64_t>(input_values[kDstTypeIndex]));
  return {y, kUInt8};
}
REGISTER_SIMPLE_INFER(kNameNpuGroupedDynamicMxQuant, NpuGroupedDynamicMxQuantFuncImpl);
}  // namespace mindspore::ops
