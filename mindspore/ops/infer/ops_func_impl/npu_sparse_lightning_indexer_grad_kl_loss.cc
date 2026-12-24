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

#include "infer/ops_func_impl/npu_sparse_lightning_indexer_grad_kl_loss.h"
#include <algorithm>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <string>
#include "abstract/dshape.h"
#include "ir/tensor.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"
#include "utils/check_convert_utils.h"
#include "utils/shape_utils.h"

namespace mindspore::ops {
namespace {
constexpr size_t kQueryIndex = 2;
constexpr size_t kKeyIndex = 3;
constexpr size_t kWeights = 4;
constexpr size_t kSparseIndices = 5;
constexpr size_t kSoftmaxMax = 6;
constexpr size_t kSoftmaxSum = 7;
constexpr size_t kQueryRope = 9;
constexpr size_t kKeyRope = 10;
constexpr size_t kSinks = 17;

void CheckRank(const PrimitivePtr &primitive, const ShapeVector &shape, const std::string &name, bool sinks = false) {
  if (IsDynamicRank(shape)) {
    return;
  }
  if (sinks ? shape.size() != 1 : (shape.size() != 3 && shape.size() != 4)) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', " << name << " must have rank "
                             << (sinks ? "1" : "3 or 4") << ", but got " << shape.size() << ".";
  }
}

void CheckTypes(const PrimitivePtr &primitive, const TypePtrList &types) {
  const std::set<TypePtr> half_types = {kFloat16, kBFloat16};
  const std::set<TypePtr> float_types = {kFloat16, kBFloat16, kFloat32};
  const auto &name = primitive->name();
  const std::map<std::string, TypePtr> main_types = {
    {"query", types[0]}, {"key", types[1]}, {"query_index", types[kQueryIndex]}, {"key_index", types[kKeyIndex]}};
  (void)CheckAndConvertUtils::CheckTensorTypeSame(main_types, half_types, name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("weights", types[kWeights], float_types, name);
  const auto weights_type = types[kWeights]->cast<TensorTypePtr>();
  if (weights_type->element()->type_id() != kNumberTypeFloat32) {
    (void)CheckAndConvertUtils::CheckTensorTypeSame({{"query", types[0]}, {"weights", types[kWeights]}}, half_types,
                                                    name);
  }
  (void)CheckAndConvertUtils::CheckTensorTypeValid("sparse_indices", types[kSparseIndices], {kInt32}, name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("softmax_max", types[kSoftmaxMax], float_types, name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("softmax_sum", types[kSoftmaxSum], {kFloat32}, name);
  for (const auto &entry : std::map<size_t, std::string>{{kQueryRope, "query_rope"}, {kKeyRope, "key_rope"}}) {
    if (types[entry.first]->type_id() != kMetaTypeNone) {
      (void)CheckAndConvertUtils::CheckTensorTypeValid(entry.second, types[entry.first], half_types, name);
    }
  }
  if (types[kSinks]->type_id() != kMetaTypeNone) {
    (void)CheckAndConvertUtils::CheckTensorTypeValid("sinks", types[kSinks], {kFloat32}, name);
  }
}
}  // namespace

BaseShapePtr NpuSparseLightningIndexerGradKlLossFuncImpl::InferShape(
  const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  CheckRank(primitive, input_args[0]->GetShape()->GetShapeVector(), "query");
  CheckRank(primitive, input_args[1]->GetShape()->GetShapeVector(), "key");
  for (const auto &entry :
       std::map<size_t, std::string>{{kQueryRope, "query_rope"}, {kKeyRope, "key_rope"}, {kSinks, "sinks"}}) {
    if (input_args[entry.first]->GetType()->type_id() != kMetaTypeNone) {
      CheckRank(primitive, input_args[entry.first]->GetShape()->GetShapeVector(), entry.second, entry.first == kSinks);
    }
  }
  return std::make_shared<abstract::TupleShape>(
    std::vector<BaseShapePtr>{input_args[kQueryIndex]->GetShape(), input_args[kKeyIndex]->GetShape(),
                              input_args[kWeights]->GetShape(), std::make_shared<abstract::Shape>(ShapeVector{1})});
}

TypePtr NpuSparseLightningIndexerGradKlLossFuncImpl::InferType(const PrimitivePtr &primitive,
                                                               const std::vector<AbstractBasePtr> &input_args) const {
  TypePtrList types;
  types.reserve(input_args.size());
  (void)std::transform(input_args.begin(), input_args.end(), std::back_inserter(types),
                       [](const AbstractBasePtr &input) { return input->GetType(); });
  CheckTypes(primitive, types);
  return std::make_shared<Tuple>(
    TypePtrList{types[kQueryIndex], types[kKeyIndex], types[kWeights], std::make_shared<TensorType>(kFloat32)});
}

ShapeArray NpuSparseLightningIndexerGradKlLossFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                                   const ValuePtrList &input_values) const {
  const auto shape = [&input_values](size_t index) {
    const auto input = input_values[index]->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(input);
    return input->shape();
  };
  CheckRank(primitive, shape(0), "query");
  CheckRank(primitive, shape(1), "key");
  for (const auto &entry :
       std::map<size_t, std::string>{{kQueryRope, "query_rope"}, {kKeyRope, "key_rope"}, {kSinks, "sinks"}}) {
    if (!input_values[entry.first]->isa<None>()) {
      CheckRank(primitive, shape(entry.first), entry.second, entry.first == kSinks);
    }
  }
  return {shape(kQueryIndex), shape(kKeyIndex), shape(kWeights), {1}};
}

TypePtrList NpuSparseLightningIndexerGradKlLossFuncImpl::InferType(const PrimitivePtr &primitive,
                                                                   const ValuePtrList &input_values) const {
  TypePtrList types;
  for (const auto &input : input_values) {
    const auto tensor = input->cast<tensor::TensorPtr>();
    types.push_back(tensor == nullptr ? kTypeNone : std::make_shared<TensorType>(tensor->Dtype()));
  }
  CheckTypes(primitive, types);
  return {types[kQueryIndex]->cast<TensorTypePtr>()->element(), types[kKeyIndex]->cast<TensorTypePtr>()->element(),
          types[kWeights]->cast<TensorTypePtr>()->element(), kFloat32};
}
REGISTER_SIMPLE_INFER(kNameNpuSparseLightningIndexerGradKlLoss, NpuSparseLightningIndexerGradKlLossFuncImpl);
}  // namespace mindspore::ops
