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

#include "infer/ops_func_impl/npu_grouped_matmul_add.h"

#include <string>

namespace mindspore::ops {
namespace {
constexpr int64_t kSelfRank = 3;
constexpr int64_t kMatrixRank = 2;
constexpr int64_t kGroupListRank = 1;
constexpr int64_t kMaxGroupCount = 1024;
constexpr int64_t kMaxMOrN = 65536;

void CheckRank(const PrimitivePtr &primitive, const std::string &name, const ShapeVector &shape, int64_t expected) {
  if (IsDynamicRank(shape) || SizeToLong(shape.size()) == expected) {
    return;
  }
  MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', '" << name << "' should be " << expected
                           << "-dimensional, but got " << shape.size() << "-dimensional.";
}

bool ShapeDimEqual(const ShapeVector &lhs, size_t lhs_index, const ShapeVector &rhs, size_t rhs_index) {
  const auto left = lhs[lhs_index];
  const auto right = rhs[rhs_index];
  return left == abstract::Shape::kShapeDimAny || right == abstract::Shape::kShapeDimAny || left == right;
}

void CheckKnownDimInRange(const PrimitivePtr &primitive, const std::string &name, int64_t value, int64_t max_value) {
  if (value == abstract::Shape::kShapeDimAny) {
    return;
  }
  if (value <= 0 || value >= max_value) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', '" << name << "' should be in (0, " << max_value
                             << "), but got " << value << ".";
  }
}

void CheckOptionValues(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) {
  const auto transpose_x = input_infos[kIndex4]->GetScalarValue<bool>();
  if (transpose_x.has_value() && !transpose_x.value()) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', 'transpose_x' only supports True.";
  }
  const auto transpose_weight = input_infos[kIndex5]->GetScalarValue<bool>();
  if (transpose_weight.has_value() && transpose_weight.value()) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', 'transpose_weight' only supports False.";
  }
  const auto group_type = input_infos[kIndex6]->GetScalarValue<int64_t>();
  if (group_type.has_value() && group_type.value() != 2) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', 'group_type' only supports 2, but got "
                             << group_type.value() << ".";
  }
  const auto group_list_type = input_infos[kIndex7]->GetScalarValue<int64_t>();
  if (group_list_type.has_value() && group_list_type.value() != 0 && group_list_type.value() != 1) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', 'group_list_type' only supports 0 or 1, but got "
                             << group_list_type.value() << ".";
  }
}
}  // namespace

ShapeArray NpuGroupedMatmulAddFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                   const InferInfoPtrList &input_infos) const {
  const auto &self_shape = input_infos[kIndex0]->GetShape();
  const auto &x_shape = input_infos[kIndex1]->GetShape();
  const auto &weight_shape = input_infos[kIndex2]->GetShape();
  const auto &group_list_shape = input_infos[kIndex3]->GetShape();
  CheckRank(primitive, "self", self_shape, kSelfRank);
  CheckRank(primitive, "x", x_shape, kMatrixRank);
  CheckRank(primitive, "weight", weight_shape, kMatrixRank);
  CheckRank(primitive, "group_list", group_list_shape, kGroupListRank);
  CheckOptionValues(primitive, input_infos);

  if (SizeToLong(self_shape.size()) != kSelfRank || SizeToLong(x_shape.size()) != kMatrixRank ||
      SizeToLong(weight_shape.size()) != kMatrixRank || SizeToLong(group_list_shape.size()) != kGroupListRank) {
    return {self_shape};
  }
  if (!ShapeDimEqual(self_shape, 0, group_list_shape, 0)) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', the first dimension of 'self' should equal the length of 'group_list', but got "
                             << self_shape[0] << " and " << group_list_shape[0] << ".";
  }
  if (!ShapeDimEqual(x_shape, 0, weight_shape, 0)) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', the first dimension of 'x' should equal the first dimension of 'weight', but got "
                             << x_shape[0] << " and " << weight_shape[0] << ".";
  }
  if (!ShapeDimEqual(self_shape, 1, x_shape, 1)) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', the second dimension of 'self' should equal the second dimension of 'x', but got "
                             << self_shape[1] << " and " << x_shape[1] << ".";
  }
  if (!ShapeDimEqual(self_shape, 2, weight_shape, 1)) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', the third dimension of 'self' should equal the second dimension of 'weight', but "
                                "got "
                             << self_shape[2] << " and " << weight_shape[1] << ".";
  }
  CheckKnownDimInRange(primitive, "x's second dimension", x_shape[1], kMaxMOrN);
  CheckKnownDimInRange(primitive, "weight's second dimension", weight_shape[1], kMaxMOrN);
  if (group_list_shape[0] != abstract::Shape::kShapeDimAny &&
      (group_list_shape[0] <= 0 || group_list_shape[0] > kMaxGroupCount)) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', the length of 'group_list' should be in (0, "
                             << kMaxGroupCount << "], but got " << group_list_shape[0] << ".";
  }
  return {self_shape};
}

std::vector<TypeId> NpuGroupedMatmulAddFuncImpl::InferType(const PrimitivePtr &primitive,
                                                           const InferInfoPtrList &input_infos) const {
  const auto &self_type = input_infos[kIndex0]->GetType();
  if (self_type != kNumberTypeFloat32) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name() << "', 'self' should be float32, but got "
                            << TypeIdToString(self_type) << ".";
  }
  const auto &x_type = input_infos[kIndex1]->GetType();
  if (x_type != kNumberTypeFloat16 && x_type != kNumberTypeBFloat16) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name() << "', 'x' should be float16 or bfloat16, but got "
                            << TypeIdToString(x_type) << ".";
  }
  const auto &weight_type = input_infos[kIndex2]->GetType();
  if (weight_type != x_type) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                            << "', 'x' and 'weight' should have the same dtype, but got " << TypeIdToString(x_type)
                            << " and " << TypeIdToString(weight_type) << ".";
  }
  const auto &group_list_type = input_infos[kIndex3]->GetType();
  if (group_list_type != kNumberTypeInt64) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name() << "', 'group_list' should be int64, but got "
                            << TypeIdToString(group_list_type) << ".";
  }
  return {self_type};
}
}  // namespace mindspore::ops
