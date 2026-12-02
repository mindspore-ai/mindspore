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

#include "kernel/ascend/aclnn/pyboost_impl/customize/foreach_add_list.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/foreach_add_scalar.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/foreach_add_scalar_list.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/foreach_add_tensor.h"
#include <algorithm>
#include <memory>
#include <numeric>
#include "include/pynative/utils/pyboost/infer_output.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_f.h"
#include "utils/ms_context.h"
#include "utils/value_utils.h"

namespace mindspore::kernel::pyboost {
namespace {
constexpr size_t kListChunk = 16;
constexpr size_t kScalarChunk = 24;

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
  if (IsFloating(type) && (scalar->isa<Int64Imm>() || scalar->isa<Int32Imm>())) {
    return std::make_shared<FP64Imm>(GetScalarCastValue<double>("_foreach_add", scalar));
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

void CheckSlowAlpha(TypeId type, const ScalarPtr &alpha) {
  if (alpha->isa<BoolImm>() && type != kNumberTypeBool) {
    MS_EXCEPTION(RuntimeError) << "Boolean alpha only supported for Boolean results.";
  }
  if (!IsFloating(type) && type != kNumberTypeComplex64 && type != kNumberTypeComplex128 &&
      (alpha->isa<FP32Imm>() || alpha->isa<FP64Imm>())) {
    MS_EXCEPTION(RuntimeError) << "For integral input tensors, argument alpha must not be a floating point number.";
  }
}
}  // namespace

std::vector<TensorPtr> ForeachAddScalarAscendCustomize(const ValueTuplePtr &self, const ScalarPtr &scalar) {
  auto outputs = InferDynamicOutput(prim::kPrimForeachAddScalar, self, scalar);
  auto inputs = ConvertValueTupleToVector<TensorPtr>(self);
  const auto real_scalar = ops::FetchRealScalar(scalar);
  TensorToDevice(inputs);
  TensorMalloc(outputs);
  if (!CanFuse(inputs) || !ScalarKeepsType(inputs.front()->data_type(), real_scalar)) {
    const ScalarPtr one = std::make_shared<Int64Imm>(1);
    for (size_t i = 0; i < inputs.size(); ++i) {
      DISPATCH_ACLNN(aclnnAdds, inputs[i], real_scalar, one, outputs[i]);
    }
    return outputs;
  }
  const auto value = AdaptScalar(real_scalar, inputs.front()->data_type());
  for (size_t start = 0; start < inputs.size(); start += kScalarChunk) {
    const auto end = std::min(start + kScalarChunk, inputs.size());
    const std::vector<TensorPtr> chunk(inputs.begin() + start, inputs.begin() + end);
    const std::vector<TensorPtr> result(outputs.begin() + start, outputs.begin() + end);
    DISPATCH_ACLNN(aclnnForeachAddScalarV2, chunk, value, result);
  }
  return outputs;
}

std::vector<TensorPtr> ForeachAddListAscendCustomize(const ValueTuplePtr &self, const ValueTuplePtr &other,
                                                     const ScalarPtr &alpha) {
  auto outputs = InferDynamicOutput(prim::kPrimForeachAddList, self, other, alpha);
  auto inputs = ConvertValueTupleToVector<TensorPtr>(self);
  const auto others = ConvertValueTupleToVector<TensorPtr>(other);
  TensorToDevice(inputs);
  TensorToDevice(others);
  TensorMalloc(outputs);
  const auto real_alpha = ops::FetchRealScalar(alpha);
  bool fused = CanFuse(inputs) && ScalarKeepsType(inputs.front()->data_type(), real_alpha);
  for (size_t i = 0; i < inputs.size(); ++i) {
    fused = fused && MatchingLayout(inputs[i], others[i]);
  }
  if (!fused) {
    for (size_t i = 0; i < inputs.size(); ++i) {
      CheckSlowAlpha(outputs[i]->data_type(), real_alpha);
      DISPATCH_ACLNN(aclnnAdd, inputs[i], others[i], real_alpha, outputs[i]);
    }
    return outputs;
  }
  const auto value = AdaptScalar(real_alpha, inputs.front()->data_type());
  for (size_t start = 0; start < inputs.size(); start += kListChunk) {
    const auto end = std::min(start + kListChunk, inputs.size());
    const std::vector<TensorPtr> chunk(inputs.begin() + start, inputs.begin() + end);
    const std::vector<TensorPtr> other_chunk(others.begin() + start, others.begin() + end);
    const std::vector<TensorPtr> result(outputs.begin() + start, outputs.begin() + end);
    DISPATCH_ACLNN(aclnnForeachAddListV2, chunk, other_chunk, value, result);
  }
  return outputs;
}

std::vector<TensorPtr> ForeachAddScalarListAscendCustomize(const ValueTuplePtr &self, const ValueTuplePtr &scalars) {
  auto outputs = InferDynamicOutput(prim::kPrimForeachAddScalarList, self, scalars);
  auto inputs = ConvertValueTupleToVector<TensorPtr>(self);
  const auto values = ConvertValueTupleToVector<ScalarPtr>(scalars);
  TensorToDevice(inputs);
  TensorMalloc(outputs);
  bool fused = CanFuse(inputs) && IsFloating(inputs.front()->data_type());
  for (size_t i = 0; i < inputs.size(); ++i) {
    fused = fused && ScalarKeepsType(inputs[i]->data_type(), values[i]);
  }
  if (!fused) {
    const ScalarPtr one = std::make_shared<Int64Imm>(1);
    for (size_t i = 0; i < inputs.size(); ++i) {
      DISPATCH_ACLNN(aclnnAdds, inputs[i], values[i], one, outputs[i]);
    }
    return outputs;
  }
  for (size_t start = 0; start < inputs.size(); start += kScalarChunk) {
    const auto end = std::min(start + kScalarChunk, inputs.size());
    const std::vector<TensorPtr> chunk(inputs.begin() + start, inputs.begin() + end);
    const std::vector<ScalarPtr> scalar_chunk(values.begin() + start, values.begin() + end);
    const std::vector<TensorPtr> result(outputs.begin() + start, outputs.begin() + end);
    DISPATCH_ACLNN(aclnnForeachAddScalarList, chunk, scalar_chunk, result);
  }
  return outputs;
}

std::vector<TensorPtr> ForeachAddTensorAscendCustomize(const ValueTuplePtr &self, const TensorPtr &other,
                                                       const ScalarPtr &alpha) {
  auto outputs = InferDynamicOutput(prim::kPrimForeachAddTensor, self, other, alpha);
  auto inputs = ConvertValueTupleToVector<TensorPtr>(self);
  TensorToDevice(inputs);
  TensorToDevice(other);
  TensorMalloc(outputs);
  const auto real_alpha = ops::FetchRealScalar(alpha);
  for (size_t i = 0; i < inputs.size(); ++i) {
    CheckSlowAlpha(outputs[i]->data_type(), real_alpha);
    DISPATCH_ACLNN(aclnnAdd, inputs[i], other, real_alpha, outputs[i]);
  }
  return outputs;
}
}  // namespace mindspore::kernel::pyboost
