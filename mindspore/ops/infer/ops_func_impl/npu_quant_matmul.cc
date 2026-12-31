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

#include "infer/ops_func_impl/npu_quant_matmul.h"
#include <algorithm>
#include <limits>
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
constexpr size_t kOutputIndex = 6;
constexpr size_t kLeftType = 7;
constexpr size_t kRightType = 8;
constexpr size_t kMatrixDims = 2;
constexpr size_t kMaxRank = 6;
constexpr int64_t kFp4E2M1 = 296;
constexpr int64_t kNibblesPerWord = 8;
constexpr int64_t kNibblesPerByte = 2;

bool IsFp4(const ValuePtr &value) {
  return value != nullptr && value->isa<Int64Imm>() && GetValue<int64_t>(value) == kFp4E2M1;
}

TypePtr ResultType(const ValuePtr &value) {
  if (value == nullptr || value->isa<None>()) {
    return kInt8;
  }
  const auto type = static_cast<TypeId>(GetValue<int64_t>(value));
  return type == kNumberTypeHiFloat8 ? kUInt8 : TypeIdToType(type);
}

bool LastTwoTransposed(const tensor::TensorPtr &x) {
  const auto &shape = x->shape();
  if (shape.size() < kMatrixDims || shape.size() > kMaxRank) {
    return false;
  }
  const auto stride = x->stride();
  const auto m = shape.size() - kMatrixDims;
  if (stride.size() != shape.size() || stride[m] != 1 || stride.back() != shape[m] ||
      (shape[m] == 1 && shape.back() == 1)) {
    return false;
  }
  auto block_size = shape[m] * shape.back();
  for (size_t i = m; i > 0; --i) {
    if (stride[i - 1] != block_size) {
      return false;
    }
    block_size *= shape[i - 1];
  }
  return true;
}

int64_t Unpack(int64_t dim, int64_t factor, const std::optional<bool> &packed) {
  if (dim < 0 || !packed.has_value()) {
    return abstract::Shape::kShapeDimAny;
  }
  if (dim > std::numeric_limits<int64_t>::max() / factor) {
    MS_LOG(EXCEPTION) << "For 'NpuQuantMatmul', packed matrix dimension overflow.";
  }
  return packed.value() ? dim * factor : dim;
}

ShapeVector BroadcastBatch(const ShapeVector &left, const ShapeVector &right) {
  const auto rank = std::max(left.size(), right.size());
  ShapeVector batch(rank - kMatrixDims, 1);
  for (size_t i = 0; i < batch.size(); ++i) {
    const auto a = i < rank - left.size() ? 1 : left[i - (rank - left.size())];
    const auto b = i < rank - right.size() ? 1 : right[i - (rank - right.size())];
    if (a > 1 && b > 1 && a != b) {
      MS_LOG(EXCEPTION) << "For 'NpuQuantMatmul', incompatible batch dimensions " << a << " and " << b << ".";
    }
    batch[i] = a < 0 || b < 0 ? abstract::Shape::kShapeDimAny : std::max(a, b);
  }
  return batch;
}

struct MatrixLayout {
  TypeId type;
  bool fp4;
  std::optional<bool> transposed;
};

ShapeVector ResultShape(const ShapeVector &a, const ShapeVector &b, const MatrixLayout &x, const MatrixLayout &w) {
  if (IsDynamicRank(a) || IsDynamicRank(b)) {
    return {abstract::Shape::kShapeRankAny};
  }
  if (a.size() < kMatrixDims || b.size() < kMatrixDims) {
    MS_LOG(EXCEPTION) << "For 'NpuQuantMatmul', both inputs must have at least two dimensions.";
  }
  if (x.type == kNumberTypeInt8 && w.type == kNumberTypeInt32) {
    return {a.front(), Unpack(b[1], kNibblesPerWord, true)};
  }
  const auto packed_n = w.transposed.has_value() ? std::optional<bool>(!w.transposed.value()) : std::nullopt;
  if (x.type == kNumberTypeFloat8E4M3FN && w.type == kNumberTypeFloat32) {
    return {a.front(), Unpack(b[1], kNibblesPerWord, packed_n)};
  }
  auto shape = BroadcastBatch(a, b);
  auto m = a[a.size() - kMatrixDims];
  auto n = b.back();
  if (x.fp4 && w.fp4) {
    if (a.size() > kMaxRank || b.size() > kMaxRank) {
      MS_LOG(EXCEPTION) << "For 'NpuQuantMatmul', MXFP4 input rank must be in [2, 6].";
    }
    m = Unpack(m, kNibblesPerByte, x.transposed);
    n = Unpack(n, kNibblesPerByte, packed_n);
  } else if (x.type == kNumberTypeInt32 && w.type == kNumberTypeInt32) {
    n = Unpack(n, kNibblesPerWord, packed_n);
  } else if (x.type == kNumberTypeFloat8E4M3FN && w.type == kNumberTypeUInt8 && w.fp4) {
    n = Unpack(n, kNibblesPerByte, packed_n);
  }
  shape.push_back(m);
  shape.push_back(n);
  return shape;
}
}  // namespace

BaseShapePtr NpuQuantMatmulFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                const std::vector<AbstractBasePtr> &args) const {
  const auto left = args[0]->GetType()->cast<TensorTypePtr>();
  const auto right = args[1]->GetType()->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(left);
  MS_EXCEPTION_IF_NULL(right);
  const MatrixLayout x{left->element()->type_id(), IsFp4(args[kLeftType]->GetValue()), std::nullopt};
  const MatrixLayout w{right->element()->type_id(), IsFp4(args[kRightType]->GetValue()), std::nullopt};
  return std::make_shared<abstract::Shape>(
    ResultShape(args[0]->GetShape()->GetShapeVector(), args[1]->GetShape()->GetShapeVector(), x, w));
}

TypePtr NpuQuantMatmulFuncImpl::InferType(const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &args) const {
  return std::make_shared<TensorType>(ResultType(args[kOutputIndex]->GetValue()));
}

ShapeArray NpuQuantMatmulFuncImpl::InferShape(const PrimitivePtr &primitive, const ValuePtrList &args) const {
  const auto a = args[0]->cast<tensor::TensorPtr>();
  const auto b = args[1]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(a);
  MS_EXCEPTION_IF_NULL(b);
  const MatrixLayout x{a->data_type(), IsFp4(args[kLeftType]), LastTwoTransposed(a)};
  const MatrixLayout w{b->data_type(), IsFp4(args[kRightType]), LastTwoTransposed(b)};
  return {ResultShape(a->shape(), b->shape(), x, w)};
}

TypePtrList NpuQuantMatmulFuncImpl::InferType(const PrimitivePtr &primitive, const ValuePtrList &args) const {
  return {ResultType(args[kOutputIndex])};
}
REGISTER_SIMPLE_INFER(kNameNpuQuantMatmul, NpuQuantMatmulFuncImpl);
}  // namespace mindspore::ops
