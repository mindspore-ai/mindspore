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

#include "infer/ops_func_impl/npu_swiglu_mx_quant_with_dual_axis.h"
#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include "abstract/dshape.h"
#include "infer/ops_func_impl/dynamic_mx_quant_common.h"
#include "ir/tensor.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "ops_utils/op_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"
#include "utils/shape_utils.h"

namespace mindspore::ops {
namespace {
constexpr size_t kGroupIndex = 1;
constexpr size_t kDstTypeIndex = 5;
constexpr int64_t kFp4E2M1 = 296;
constexpr int64_t kFp4E1M2 = 297;
constexpr int64_t kPairWidth = dynamic_mx_quant::kMxBlockSize * dynamic_mx_quant::kMxScalePairSize;

bool IsPacked(int64_t dst_type) { return dst_type == kFp4E2M1 || dst_type == kFp4E1M2; }

TypePtr QuantizedType(const PrimitivePtr &primitive, const std::optional<int64_t> &dst_type) {
  if (!dst_type.has_value()) {
    return kTypeAny;
  }
  switch (dst_type.value()) {
    case dynamic_mx_quant::kDstTypeFp8E5M2:
    case dynamic_mx_quant::kDstTypeFp8E5M2Alias:
      return kFloat8E5M2;
    case dynamic_mx_quant::kDstTypeFp8E4M3Fn:
    case dynamic_mx_quant::kDstTypeFp8E4M3FnAlias:
      return kFloat8E4M3FN;
    case kFp4E2M1:
    case kFp4E1M2:
      return kUInt8;
    default:
      MS_LOG(EXCEPTION) << "For '" << primitive->name() << "', unsupported dst_type " << dst_type.value() << ".";
  }
  return nullptr;
}

int64_t GroupPairs(const PrimitivePtr &primitive, int64_t rows, const ShapeVector &group) {
  if (group.empty()) {
    MS_EXCEPTION(IndexError) << "For '" << primitive->name() << "', group_index must have a first dimension.";
  }
  if (rows < 0 || group.front() < 0) {
    return abstract::Shape::kShapeDimAny;
  }
  return rows / kPairWidth + group.front();
}

ShapeArray OutputShapes(const PrimitivePtr &primitive, ShapeVector y, const std::optional<ShapeVector> &group,
                        const std::optional<int64_t> &dst_type) {
  if (IsDynamicRank(y)) {
    return {y, y, y, y};
  }
  if (y.size() < 2) {
    MS_LOG(EXCEPTION) << "For '" << primitive->name() << "', x must have at least two dimensions.";
  }
  if (y.back() >= 0) {
    if (y.back() % 2 != 0) {
      MS_LOG(EXCEPTION) << "For '" << primitive->name() << "', the last dimension of x must be even.";
    }
    y.back() /= 2;
  }
  // Scale descriptors count logical values before two FP4 values are packed into a byte.
  const auto scale1 = dynamic_mx_quant::InferScaleShape(y, -1, dynamic_mx_quant::kMxBlockSize);
  auto scale2 = dynamic_mx_quant::InferScaleShape(y, -2, dynamic_mx_quant::kMxBlockSize);
  if (group.has_value()) {
    const auto row_axis = y.size() - 2;
    scale2[row_axis] = GroupPairs(primitive, y[row_axis], group.value());
  }
  if (!dst_type.has_value()) {
    y.back() = abstract::Shape::kShapeDimAny;
  } else if (IsPacked(dst_type.value()) && y.back() >= 0) {
    if (y.back() % 2 != 0) {
      MS_LOG(EXCEPTION) << "For '" << primitive->name() << "', FP4 requires an even output width before packing.";
    }
    y.back() /= 2;
  }
  return {y, scale1, y, scale2};
}
}  // namespace

BaseShapePtr NpuSwigluMxQuantWithDualAxisFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                              const std::vector<AbstractBasePtr> &input_args) const {
  const auto &group = input_args[kGroupIndex];
  std::optional<ShapeVector> group_shape;
  if (!group->GetType()->isa<TypeNone>()) {
    group_shape = group->GetShape()->GetShapeVector();
  }
  const auto shapes = OutputShapes(primitive, input_args[0]->GetShape()->GetShapeVector(), group_shape,
                                   GetScalarValue<int64_t>(input_args[kDstTypeIndex]->GetValue()));
  std::vector<BaseShapePtr> outputs(shapes.size());
  (void)std::transform(shapes.begin(), shapes.end(), outputs.begin(),
                       [](const ShapeVector &shape) { return std::make_shared<abstract::Shape>(shape); });
  return std::make_shared<abstract::TupleShape>(outputs);
}

TypePtr NpuSwigluMxQuantWithDualAxisFuncImpl::InferType(const PrimitivePtr &primitive,
                                                        const std::vector<AbstractBasePtr> &input_args) const {
  const auto y = QuantizedType(primitive, GetScalarValue<int64_t>(input_args[kDstTypeIndex]->GetValue()));
  return std::make_shared<Tuple>(TypePtrList{std::make_shared<TensorType>(y), std::make_shared<TensorType>(kUInt8),
                                             std::make_shared<TensorType>(y), std::make_shared<TensorType>(kUInt8)});
}

ShapeArray NpuSwigluMxQuantWithDualAxisFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                            const ValuePtrList &input_values) const {
  const auto x = input_values[0]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(x);
  const auto group = input_values[kGroupIndex]->cast<tensor::TensorPtr>();
  std::optional<ShapeVector> group_shape;
  if (group != nullptr) {
    group_shape = group->shape();
  }
  return OutputShapes(primitive, x->shape(), group_shape, GetScalarValue<int64_t>(input_values[kDstTypeIndex]));
}

TypePtrList NpuSwigluMxQuantWithDualAxisFuncImpl::InferType(const PrimitivePtr &primitive,
                                                            const ValuePtrList &input_values) const {
  const auto y = QuantizedType(primitive, GetScalarValue<int64_t>(input_values[kDstTypeIndex]));
  return {y, kUInt8, y, kUInt8};
}
REGISTER_SIMPLE_INFER(kNameNpuSwigluMxQuantWithDualAxis, NpuSwigluMxQuantWithDualAxisFuncImpl);
}  // namespace mindspore::ops
