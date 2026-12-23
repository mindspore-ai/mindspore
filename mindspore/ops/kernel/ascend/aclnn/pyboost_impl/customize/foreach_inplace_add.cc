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

#include "kernel/ascend/aclnn/pyboost_impl/customize/foreach_inplace_add_list.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/foreach_inplace_add_scalar.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/foreach_inplace_add_scalar_list.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/foreach_inplace_add_tensor.h"
#include <algorithm>
#include <memory>
#include <numeric>
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "mindspore/ops/ops_utils/memory_overlap.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "utils/ms_context.h"
#include "utils/value_utils.h"

namespace mindspore::kernel::pyboost {
namespace {
namespace inplace_add {
constexpr size_t kListChunk = 24;
constexpr size_t kScalarChunk = 48;

bool IsFloating(TypeId type) {
  return type == kNumberTypeFloat16 || type == kNumberTypeBFloat16 || type == kNumberTypeFloat32 ||
         type == kNumberTypeFloat64;
}

bool IsDense(const TensorPtr &input) {
  if (input->is_contiguous()) {
    return true;
  }
  const auto &shape = input->shape();
  const auto &stride = input->stride();
  std::vector<size_t> dims(shape.size());
  std::iota(dims.begin(), dims.end(), 0);
  std::sort(dims.begin(), dims.end(), [&stride](size_t a, size_t b) { return stride[a] < stride[b]; });
  int64_t expected = 1;
  for (const auto dim : dims) {
    if (shape[dim] == 0) {
      return true;
    }
    if (shape[dim] == 1) {
      continue;
    }
    if (stride[dim] != expected) {
      return false;
    }
    expected *= shape[dim];
  }
  return true;
}

void CheckNotEmpty(const std::vector<TensorPtr> &inputs) {
  if (inputs.empty()) {
    MS_EXCEPTION(RuntimeError) << "For '_foreach_add_', Tensor list must have at least one tensor.";
  }
}

bool CanFuse(const std::vector<TensorPtr> &inputs) {
  const auto soc = MsContext::GetInstance()->ascend_soc_version();
  if (soc != "ascend910b" && soc != "ascend910_93" && soc != "ascend950") {
    return false;
  }
  const auto first = inputs.front();
  return std::all_of(inputs.begin(), inputs.end(), [&first](const auto &input) {
    return input->data_type() == first->data_type() && input->device_type() == first->device_type() && IsDense(input);
  });
}

bool ScalarKeepsType(TypeId type, const ScalarPtr &scalar) {
  if (scalar->isa<ComplexImm>()) {
    return type == kNumberTypeComplex64 || type == kNumberTypeComplex128;
  }
  return ops::PromoteTensorScalarType(type, scalar->type()->type_id()) == type;
}

ScalarPtr AdaptScalar(const ScalarPtr &scalar, TypeId type) {
  const auto real_scalar = ops::FetchRealScalar(scalar);
  // The fixed PTA adaptToDouble converts integral (but not bool) scalars for floating input lists.
  if (IsFloating(type) && (scalar->isa<Int64Imm>() || scalar->isa<Int32Imm>())) {
    return std::make_shared<FP64Imm>(GetScalarCastValue<double>("_foreach_add_", scalar));
  }
  return real_scalar;
}

bool MatchingLayout(const TensorPtr &left, const TensorPtr &right) {
  if (left->shape() != right->shape() || left->data_type() != right->data_type() ||
      left->device_type() != right->device_type() || !IsDense(right)) {
    return false;
  }
  const auto &shape = left->shape();
  for (size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] != 1 && left->stride()[i] != right->stride()[i]) {
      return false;
    }
  }
  return true;
}
}  // namespace inplace_add
}  // namespace

std::vector<TensorPtr> ForeachInplaceAddScalarAscendCustomize(const ValueTuplePtr &self, const ScalarPtr &scalar) {
  auto inputs = ConvertValueTupleToVector<TensorPtr>(self);
  inplace_add::CheckNotEmpty(inputs);
  const auto real_scalar = ops::FetchRealScalar(scalar);
  TensorToDevice(inputs);
  if (!inplace_add::CanFuse(inputs) || !inplace_add::ScalarKeepsType(inputs.front()->data_type(), real_scalar)) {
    const ScalarPtr one = std::make_shared<Int64Imm>(1);
    for (const auto &input : inputs) {
      DISPATCH_ACLNN(aclnnInplaceAdds, input, real_scalar, one);
    }
    return inputs;
  }
  const auto value = inplace_add::AdaptScalar(real_scalar, inputs.front()->data_type());
  for (size_t start = 0; start < inputs.size(); start += inplace_add::kScalarChunk) {
    const auto end = std::min(start + inplace_add::kScalarChunk, inputs.size());
    const std::vector<TensorPtr> chunk(inputs.begin() + start, inputs.begin() + end);
    DISPATCH_ACLNN(aclnnForeachAddScalarV2, chunk, value, chunk);
  }
  return inputs;
}

std::vector<TensorPtr> ForeachInplaceAddListAscendCustomize(const ValueTuplePtr &self, const ValueTuplePtr &other,
                                                            const ScalarPtr &alpha) {
  auto inputs = ConvertValueTupleToVector<TensorPtr>(self);
  auto others = ConvertValueTupleToVector<TensorPtr>(other);
  inplace_add::CheckNotEmpty(inputs);
  inplace_add::CheckNotEmpty(others);
  if (inputs.size() != others.size()) {
    MS_EXCEPTION(RuntimeError) << "For '_foreach_add_', Tensor lists must have the same number of tensors.";
  }
  TensorToDevice(inputs);
  TensorToDevice(others);
  const auto real_alpha = ops::FetchRealScalar(alpha);
  bool fused = inplace_add::CanFuse(inputs) && inplace_add::ScalarKeepsType(inputs.front()->data_type(), real_alpha);
  for (size_t i = 0; i < inputs.size(); ++i) {
    mindspore::pyboost::CheckMemoryOverlap({inputs[i], others[i]}, {inputs[i]});
    fused = fused && inplace_add::MatchingLayout(inputs[i], others[i]);
  }
  if (!fused) {
    for (size_t i = 0; i < inputs.size(); ++i) {
      DISPATCH_ACLNN(aclnnInplaceAdd, inputs[i], others[i], real_alpha);
    }
    return inputs;
  }
  const auto value = inplace_add::AdaptScalar(real_alpha, inputs.front()->data_type());
  for (size_t start = 0; start < inputs.size(); start += inplace_add::kListChunk) {
    const auto end = std::min(start + inplace_add::kListChunk, inputs.size());
    const std::vector<TensorPtr> chunk(inputs.begin() + start, inputs.begin() + end);
    const std::vector<TensorPtr> other_chunk(others.begin() + start, others.begin() + end);
    DISPATCH_ACLNN(aclnnForeachAddListV2, chunk, other_chunk, value, chunk);
  }
  return inputs;
}

std::vector<TensorPtr> ForeachInplaceAddScalarListAscendCustomize(const ValueTuplePtr &self,
                                                                  const ValueTuplePtr &scalars) {
  auto inputs = ConvertValueTupleToVector<TensorPtr>(self);
  const auto values = ConvertValueTupleToVector<ScalarPtr>(scalars);
  inplace_add::CheckNotEmpty(inputs);
  if (inputs.size() != values.size()) {
    MS_EXCEPTION(RuntimeError) << "For '_foreach_add_', Tensor list must have same number of elements as scalar list.";
  }
  TensorToDevice(inputs);
  bool fused = inplace_add::CanFuse(inputs) && inplace_add::IsFloating(inputs.front()->data_type());
  for (size_t i = 0; i < inputs.size(); ++i) {
    fused = fused && inplace_add::ScalarKeepsType(inputs[i]->data_type(), values[i]);
  }
  if (!fused) {
    const ScalarPtr one = std::make_shared<Int64Imm>(1);
    for (size_t i = 0; i < inputs.size(); ++i) {
      DISPATCH_ACLNN(aclnnInplaceAdds, inputs[i], values[i], one);
    }
    return inputs;
  }
  for (size_t start = 0; start < inputs.size(); start += inplace_add::kScalarChunk) {
    const auto end = std::min(start + inplace_add::kScalarChunk, inputs.size());
    const std::vector<TensorPtr> chunk(inputs.begin() + start, inputs.begin() + end);
    const std::vector<ScalarPtr> scalar_chunk(values.begin() + start, values.begin() + end);
    DISPATCH_ACLNN(aclnnForeachAddScalarList, chunk, scalar_chunk, chunk);
  }
  return inputs;
}

std::vector<TensorPtr> ForeachInplaceAddTensorAscendCustomize(const ValueTuplePtr &self, const TensorPtr &other,
                                                              const ScalarPtr &alpha) {
  // CompositeExplicitAutograd's foreach Tensor overload accepts only a scalar Tensor.
  if (!other->shape().empty()) {
    MS_EXCEPTION(RuntimeError) << "For '_foreach_add_', scalar tensor expected to be 0 dim but it has "
                               << other->shape().size() << " dimensions.";
  }
  auto inputs = ConvertValueTupleToVector<TensorPtr>(self);
  inplace_add::CheckNotEmpty(inputs);
  TensorToDevice(inputs);
  TensorToDevice(other);
  const auto real_alpha = ops::FetchRealScalar(alpha);
  for (const auto &input : inputs) {
    mindspore::pyboost::CheckMemoryOverlap({input, other}, {input});
    DISPATCH_ACLNN(aclnnInplaceAdd, input, other, real_alpha);
  }
  return inputs;
}
}  // namespace mindspore::kernel::pyboost
