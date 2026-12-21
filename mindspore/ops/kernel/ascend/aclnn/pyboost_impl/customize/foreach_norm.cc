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

#include "kernel/ascend/aclnn/pyboost_impl/customize/foreach_norm.h"
#include <algorithm>
#include <limits>
#include <memory>
#include <numeric>
#include "include/pynative/utils/pyboost/functions/auto_generate/functions.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_f.h"
#include "utils/ms_context.h"

namespace mindspore::kernel::pyboost {
namespace {
constexpr size_t kNormChunkSize = 24;

double NormOrder(const ScalarPtr &ord) {
  if (ord->isa<Int64Imm>()) {
    return static_cast<double>(GetValue<int64_t>(ord));
  }
  if (ord->isa<Int32Imm>()) {
    return GetValue<int32_t>(ord);
  }
  if (ord->isa<FP32Imm>()) {
    return ops::GetDoubleValueFromScalar(ord->cast<FP32ImmPtr>());
  }
  if (ord->isa<FP64Imm>()) {
    return GetValue<double>(ord);
  }
  MS_EXCEPTION(RuntimeError) << "For '_foreach_norm', ord must be an integer or float.";
}

bool IsNonOverlappingDense(const tensor::TensorPtr &input) {
  if (input->is_contiguous()) {
    return true;
  }
  const auto &shape = input->shape();
  const auto &stride = input->stride();
  std::vector<size_t> dimensions(shape.size());
  std::iota(dimensions.begin(), dimensions.end(), 0);
  std::sort(dimensions.begin(), dimensions.end(), [&stride](size_t a, size_t b) { return stride[a] < stride[b]; });
  int64_t expected = 1;
  for (const auto dim : dimensions) {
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

bool UseFusedNorm(const std::vector<tensor::TensorPtr> &inputs, double order) {
  const auto soc = MsContext::GetInstance()->ascend_soc_version();
  const bool is_a5 = soc == "ascend950";
  const bool is_a2 = soc == "ascend910b" || soc == "ascend910_93";
  if (!(is_a2 || is_a5) ||
      !(order == 1.0 || order == 2.0 || (is_a5 && order == std::numeric_limits<double>::infinity()))) {
    return false;
  }
  const auto first_type = inputs.front()->data_type();
  return std::all_of(inputs.begin(), inputs.end(), [first_type](const auto &input) {
    const auto type = input->data_type();
    return IsNonOverlappingDense(input) && type == first_type &&
           (type == kNumberTypeFloat16 || type == kNumberTypeFloat32 || type == kNumberTypeBFloat16 ||
            type == kNumberTypeFloat64);
  });
}
}  // namespace

std::vector<tensor::TensorPtr> ForeachNormAscendCustomize(const ValueTuplePtr &self, const ScalarPtr &ord,
                                                          const std::optional<Int64ImmPtr> &dtype) {
  const auto order = NormOrder(ord);
  auto outputs = InferDynamicOutput(prim::kPrimForeachNorm, self, ord, dtype);
  auto inputs = ConvertValueTupleToVector<tensor::TensorPtr>(self);
  const bool fused = UseFusedNorm(inputs, order);
  TensorToDevice(inputs);
  TensorMalloc(outputs);
  if (!fused) {
    // PTA's slow route calls linalg_vector_norm independently, without a preliminary cast.
    const std::vector<int64_t> dims;
    for (size_t i = 0; i < inputs.size(); ++i) {
      const auto output_type =
        dtype.has_value() ? static_cast<TypeId>(GetValue<int64_t>(dtype.value())) : inputs[i]->data_type();
      DISPATCH_ACLNN(aclnnLinalgVectorNorm, inputs[i], ord, dims, false, output_type, outputs[i]);
    }
    return outputs;
  }
  // Only the fused route casts inputs when dtype is explicitly promoted, as in PTA.
  if (dtype.has_value() && inputs.front()->data_type() != static_cast<TypeId>(GetValue<int64_t>(dtype.value()))) {
    for (auto &input : inputs) {
      input = cast(input, dtype.value());
    }
  }
  for (size_t start = 0; start < inputs.size(); start += kNormChunkSize) {
    const auto end = std::min(start + kNormChunkSize, inputs.size());
    const std::vector<tensor::TensorPtr> chunk(inputs.begin() + start, inputs.begin() + end);
    const std::vector<tensor::TensorPtr> result(outputs.begin() + start, outputs.begin() + end);
    DISPATCH_ACLNN(aclnnForeachNorm, chunk, ord, result);
  }
  return outputs;
}
}  // namespace mindspore::kernel::pyboost
