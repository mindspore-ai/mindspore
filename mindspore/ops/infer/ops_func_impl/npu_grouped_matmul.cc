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

#include "infer/ops_func_impl/npu_grouped_matmul.h"

#include <algorithm>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "abstract/ops/primitive_infer_map.h"
#include "ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore::ops {
namespace npu_grouped_matmul {
namespace {
constexpr size_t kXIndex = 0;
constexpr size_t kWeightIndex = 1;
constexpr size_t kGroupListIndex = 8;
constexpr size_t kSplitItemIndex = 12;
constexpr size_t kGroupTypeIndex = 13;
constexpr size_t kActTypeIndex = 15;
constexpr size_t kTuningConfigIndex = 16;
constexpr size_t kTensorOutputDtypeIndex = 17;
constexpr size_t kListOutputDtypeIndex = 16;
constexpr size_t kXDtypeIndex = 18;
constexpr size_t kWeightDtypeIndex = 19;
constexpr int64_t kKGroup = 2;
constexpr int64_t kInt4PerByte = 2;
constexpr int64_t kPackedInt4PerInt32 = 8;
constexpr int64_t kUnknownDimension = abstract::Shape::kShapeDimAny;

struct Inputs {
  std::vector<InferInfoPtr> x;
  std::vector<InferInfoPtr> weight;
  int64_t group_count;
  bool single_weight;
  int64_t weight_count;
};

std::vector<InferInfoPtr> GetTensorSequence(const PrimitivePtr &primitive, const InferInfoPtr &input,
                                            const std::string &arg_name) {
  if (MS_UNLIKELY(!input->IsSequence() || input->IsDynamicSequence())) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name() << "', '" << arg_name
                            << "' must be a fixed-length tuple or list of Tensors.";
  }
  auto elements = input->GetSequenceElements();
  if (MS_UNLIKELY(elements.empty())) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', neither x nor weight may be empty.";
  }
  for (size_t i = 0; i < elements.size(); ++i) {
    const auto &shape = elements[i]->GetShape();
    if (MS_UNLIKELY(!IsDynamicRank(shape) && shape.size() < kIndex2)) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', " << arg_name << "[" << i
                               << "] must have at least two dimensions, but got " << shape << ".";
    }
  }
  return elements;
}

std::optional<int64_t> GetOptionalInt(const InferInfoPtr &input, int64_t default_value) {
  return input->IsNone() ? std::make_optional(default_value) : input->GetScalarValue<int64_t>();
}

std::optional<int64_t> GetGroupType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos,
                                    bool tensor_group_list) {
  if (!tensor_group_list) {
    return -1;
  }
  if (MS_UNLIKELY(input_infos[kGroupTypeIndex]->IsNone())) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', requires manual passing group_type, current is None.";
  }
  return input_infos[kGroupTypeIndex]->GetScalarValue<int64_t>();
}

int64_t GetGroupCount(const PrimitivePtr &primitive, const InferInfoPtr &group_list, bool tensor_group_list) {
  if (group_list->IsNone()) {
    return 0;
  }
  if (!tensor_group_list) {
    if (MS_UNLIKELY(!group_list->IsSequence() || group_list->IsDynamicSequence())) {
      MS_EXCEPTION(TypeError) << "For '" << primitive->name() << "', group_list must be a fixed-length integer list.";
    }
    return SizeToLong(group_list->GetSequenceElements().size());
  }
  if (MS_UNLIKELY(group_list->GetType() != kNumberTypeInt64)) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name() << "', group_list must have int64 dtype.";
  }
  const auto &shape = group_list->GetShape();
  if (IsDynamicRank(shape)) {
    return kUnknownDimension;
  }
  if (MS_UNLIKELY(shape.empty())) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', group_list must not be scalar.";
  }
  return shape[kIndex0];
}

Inputs GetInputs(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos, bool tensor_group_list) {
  auto x = GetTensorSequence(primitive, input_infos[kXIndex], "x");
  auto weight = GetTensorSequence(primitive, input_infos[kWeightIndex], "weight");
  if (!tensor_group_list) {
    for (size_t i = 0; i < weight.size(); ++i) {
      const auto &weight_shape = weight[i]->GetShape();
      if (!IsDynamicRank(weight_shape) && weight_shape.size() != kIndex2) {
        MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', list-overload weight[" << i
                                 << "] must be 2 dimensional, but got " << weight_shape << ".";
      }
    }
  }
  const auto &shape = weight[kIndex0]->GetShape();
  const bool single_weight =
    tensor_group_list && weight.size() == kIndex1 && !IsDynamicRank(shape) && shape.size() == kIndex3;
  const auto weight_count = single_weight ? shape[kIndex0] : SizeToLong(weight.size());
  if (MS_UNLIKELY(weight_count == 0)) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', the number of weight matrices must be positive.";
  }
  return {std::move(x), std::move(weight), GetGroupCount(primitive, input_infos[kGroupListIndex], tensor_group_list),
          single_weight, weight_count};
}

void CheckFourBitRepresentation(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos,
                                const Inputs &inputs, bool tensor_group_list) {
  for (const auto &x : inputs.x) {
    if (x->GetType() == kNumberTypeInt4) {
      MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                              << "', native qint4x2 inputs require an unsupported logical INT4 descriptor conversion.";
    }
  }
  if (!tensor_group_list) {
    for (const auto &weight : inputs.weight) {
      if (weight->GetType() == kNumberTypeInt4) {
        MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                                << "', native qint4x2 weights require the Tensor group_list overload.";
      }
    }
    return;
  }
  const auto &weight_dtype_info = input_infos[kWeightDtypeIndex];
  if (!weight_dtype_info->IsNone()) {
    const auto weight_dtype = weight_dtype_info->GetScalarValue<int64_t>();
    const bool native_int4 = std::any_of(inputs.weight.begin(), inputs.weight.end(),
                                         [](const InferInfoPtr &w) { return w->GetType() == kNumberTypeInt4; });
    if (native_int4 && weight_dtype.has_value() && static_cast<TypeId>(weight_dtype.value()) != kNumberTypeInt4) {
      MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                              << "', native int4 weights require weight_dtype to be int4 or omitted.";
    }
  }
  for (size_t i = kXDtypeIndex; i < input_infos.size(); ++i) {
    if (input_infos[i]->IsNone()) {
      continue;
    }
    const auto dtype = input_infos[i]->GetScalarValue<int64_t>();
    if (dtype.has_value() && static_cast<TypeId>(dtype.value()) == kNumberTypeInt4) {
      MS_EXCEPTION(TypeError)
        << "For '" << primitive->name()
        << "', qint4x2 logical dtype overrides require an unsupported INT4 descriptor conversion.";
    }
  }
}

void CheckMultipleOutputCounts(const PrimitivePtr &primitive, const Inputs &inputs) {
  if (inputs.group_count > 0) {
    if (MS_UNLIKELY(inputs.x.size() != kIndex1 ||
                    (inputs.weight_count != kUnknownDimension && inputs.weight_count != inputs.group_count))) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                               << "', when split_item is 0 or 1 and group_list is not empty, x must contain one "
                                  "Tensor and the number of weights must equal the number of groups.";
    }
  } else if (inputs.group_count == 0 && inputs.weight_count != kUnknownDimension &&
             SizeToLong(inputs.x.size()) != inputs.weight_count) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', when split_item is 0 or 1 and group_list is empty, x and weight must contain "
                                "the same number of matrices.";
  }
}

int64_t GetWeightN(const Inputs &inputs, size_t output_index, bool tensor_group_list) {
  const auto index = inputs.single_weight ? kIndex0 : output_index;
  const auto &shape = inputs.weight.at(index)->GetShape();
  if (IsDynamicRank(shape)) {
    return kUnknownDimension;
  }
  const auto n = tensor_group_list ? shape.back() : shape[kIndex1];
  return tensor_group_list && inputs.weight.at(index)->GetType() == kNumberTypeInt4 && n != kUnknownDimension
           ? n * kInt4PerByte
           : n;
}

int64_t GetM(const InferInfoPtr &x) {
  const auto &shape = x->GetShape();
  return IsDynamicRank(shape) ? kUnknownDimension : shape[kIndex0];
}

int64_t GetGroupAxisSize(const InferInfoPtr &x) {
  const auto &shape = x->GetShape();
  if (IsDynamicRank(shape) || shape.size() < kIndex2) {
    return kUnknownDimension;
  }
  return shape[shape.size() - kIndex2];
}

int64_t SumM(const Inputs &inputs) {
  int64_t total = 0;
  for (const auto &x : inputs.x) {
    const auto m = GetM(x);
    if (m == kUnknownDimension) {
      return kUnknownDimension;
    }
    total += m;
  }
  return total;
}

std::optional<std::vector<int64_t>> GetGroupRows(const PrimitivePtr &primitive, const InferInfoPtr &group_list,
                                                 int64_t group_count) {
  if (group_count == 0) {
    return std::vector<int64_t>{};
  }
  const auto values = group_list->GetArrayValue<int64_t>();
  if (!values.has_value() || values->HasUnknownValue() || SizeToLong(values->size()) != group_count) {
    return std::nullopt;
  }
  std::vector<int64_t> rows;
  int64_t previous = 0;
  for (const auto value : values->ToVector()) {
    if (MS_UNLIKELY(value < previous)) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                               << "', group_list must be nonnegative and monotonically nondecreasing for "
                                  "multiple outputs.";
    }
    rows.push_back(value - previous);
    previous = value;
  }
  return rows;
}

ShapeArray InferSeparateOutputs(const Inputs &inputs, bool tensor_group_list) {
  ShapeArray outputs;
  for (size_t i = 0; i < inputs.x.size(); ++i) {
    auto shape = inputs.x[i]->GetShape();
    if (!IsDynamicRank(shape)) {
      shape.back() = GetWeightN(inputs, i, tensor_group_list);
    }
    outputs.push_back(shape);
  }
  return outputs;
}

ShapeArray InferGroupedOutputs(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos, const Inputs &inputs,
                               bool tensor_group_list, int64_t group_type) {
  auto count = inputs.group_count;
  if (tensor_group_list && (group_type == kKGroup || count == kUnknownDimension)) {
    count = inputs.weight_count;
  }
  if (MS_UNLIKELY(count == kUnknownDimension)) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', the group count must be known because it determines the number of outputs.";
  }
  const bool k_group = tensor_group_list && group_type == kKGroup;
  // Tensor values may describe a strided host view. InferInfo's generic array reader
  // does not preserve that view, so the dedicated runtime reader resolves M instead.
  const auto rows = tensor_group_list ? std::nullopt : GetGroupRows(primitive, input_infos[kGroupListIndex], count);
  ShapeArray outputs;
  for (int64_t i = 0; i < count; ++i) {
    const auto m =
      k_group ? GetM(inputs.x[kIndex0]) : (rows.has_value() ? rows.value()[LongToSize(i)] : kUnknownDimension);
    outputs.push_back({m, GetWeightN(inputs, LongToSize(i), tensor_group_list)});
  }
  return outputs;
}

int64_t GetSingleOutputN(const InferInfoPtrList &input_infos, const Inputs &inputs, bool tensor_group_list,
                         int64_t group_type) {
  const auto n = GetWeightN(inputs, kIndex0, tensor_group_list);
  if (!tensor_group_list || n == kUnknownDimension) {
    return n;
  }
  const auto weight_type = inputs.weight[kIndex0]->GetType();
  if (weight_type == kNumberTypeInt32 && (inputs.x.size() > kIndex1 || group_type == kKGroup)) {
    return n * kPackedInt4PerInt32;
  }
  // Packed weights and descriptor overrides can change N depending on runtime strides.
  if (weight_type == kNumberTypeInt32 || weight_type == kNumberTypeInt4 ||
      (weight_type == kNumberTypeFloat32 && weight_type != inputs.x[kIndex0]->GetType()) ||
      !input_infos[kXDtypeIndex]->IsNone() || !input_infos[kWeightDtypeIndex]->IsNone()) {
    return kUnknownDimension;
  }
  return n;
}

ShapeArray InferSingleOutput(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos, const Inputs &inputs,
                             bool tensor_group_list, int64_t group_type) {
  const auto n = GetSingleOutputN(input_infos, inputs, tensor_group_list, group_type);
  const auto m = SumM(inputs);
  if (tensor_group_list && inputs.x.size() == kIndex1 && group_type == kKGroup) {
    if (MS_UNLIKELY(inputs.weight_count != kUnknownDimension && inputs.weight_count != 1)) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                               << "', when group_type is 2 and split_item is 2 or 3, the number of weights must be 1.";
    }
    return {{inputs.group_count, m, n}};
  }
  return {{m, n}};
}
}  // namespace

void CheckSplitItem(const PrimitivePtr &primitive, const std::optional<int64_t> &split_item) {
  if (split_item.has_value() && MS_UNLIKELY(split_item.value() < 0 || split_item.value() > 3)) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', split_item must be 0, 1, 2, or 3, but got "
                             << split_item.value() << ".";
  }
}

void CheckGroupType(const PrimitivePtr &primitive, const std::optional<int64_t> &group_type) {
  if (group_type.has_value() &&
      MS_UNLIKELY(group_type.value() != -1 && group_type.value() != 0 && group_type.value() != kKGroup)) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', group_type must be -1, 0, or 2, but got "
                             << group_type.value() << ".";
  }
}

void CheckGroupListShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos, bool tensor_group_list) {
  if (!tensor_group_list || input_infos[kGroupListIndex]->IsNone()) {
    return;
  }
  const auto &group_shape = input_infos[kGroupListIndex]->GetShape();
  if (!IsDynamicRank(group_shape) &&
      std::any_of(group_shape.begin(), group_shape.end(), [](int64_t dim) { return dim == 0; })) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', a Tensor group_list must not be empty; use None or group_list=[] for "
                                "independent products.";
  }
}

void CheckGroupListNoneMultipleOutputs(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos,
                                       const Inputs &inputs, const std::optional<int64_t> &split_item,
                                       const std::optional<int64_t> &group_type, bool tensor_group_list) {
  if (!tensor_group_list || !input_infos[kGroupListIndex]->IsNone() || !split_item.has_value() ||
      split_item.value() >= kKGroup || !group_type.has_value()) {
    return;
  }
  if (MS_UNLIKELY(group_type.value() != -1)) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', group_list=None with split_item 0 or 1 supports only group_type=-1.";
  }
  if (MS_UNLIKELY(inputs.single_weight)) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', group_list=None with split_item 0 or 1 does not support a single 3-D "
                                "stacked weight; provide group_list or separate weights.";
  }
}

void CheckGroupListNoneActivation(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos,
                                  bool tensor_group_list) {
  if (!tensor_group_list || !input_infos[kGroupListIndex]->IsNone()) {
    return;
  }
  const auto act_type = GetOptionalInt(input_infos[kActTypeIndex], 0);
  if (MS_UNLIKELY(act_type.has_value() && act_type.value() != 0)) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', group_list=None does not support act_type=" << act_type.value()
                             << "; provide group_list.";
  }
}

void CheckTuningConfig(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos, const Inputs &inputs,
                       bool tensor_group_list) {
  if (!tensor_group_list || input_infos[kTuningConfigIndex]->IsNone()) {
    return;
  }
  const auto tuning = input_infos[kTuningConfigIndex]->GetArrayValue<int64_t>();
  if (!tuning.has_value() || tuning->HasUnknownValue() || tuning->size() == 0) {
    return;
  }
  const auto first = tuning->ToVector()[kIndex0];
  int64_t max_rows = 0;
  bool known = true;
  for (const auto &x : inputs.x) {
    const auto rows = GetGroupAxisSize(x);
    if (rows == kUnknownDimension || rows < 0) {
      known = false;
      break;
    }
    max_rows = std::max(max_rows, rows);
  }
  if (MS_UNLIKELY(first < 0 || (known && first > max_rows))) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', tuning_config[0] must be in [0, max x rows], but got " << first << " (max x rows "
                             << (known ? std::to_string(max_rows) : "unknown") << ").";
  }
}

bool AllXMatrices2D(const std::vector<InferInfoPtr> &x) {
  return std::all_of(x.begin(), x.end(), [](const InferInfoPtr &item) {
    const auto &shape = item->GetShape();
    return IsDynamicRank(shape) || shape.size() == kIndex2;
  });
}

void CheckGroupListNoneCombinedOutputs(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos,
                                       const Inputs &inputs, const std::optional<int64_t> &split_item,
                                       const std::optional<int64_t> &group_type, bool tensor_group_list) {
  if (!tensor_group_list || !split_item.has_value() || split_item.value() < kKGroup || !group_type.has_value() ||
      !input_infos[kGroupListIndex]->IsNone()) {
    return;
  }
  const bool multi_independent_combined =
    group_type.value() == 0 && inputs.x.size() > kIndex1 &&
    (inputs.weight_count == kUnknownDimension || inputs.weight_count > static_cast<int64_t>(kIndex1)) &&
    !inputs.single_weight;
  if (MS_UNLIKELY(multi_independent_combined && !AllXMatrices2D(inputs.x))) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', group_list=None with split_item >= 2 supports only 2-D x matrices.";
  }
  if (!multi_independent_combined) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', group_list=None with split_item >= 2 is supported only for group_type=0 "
                                "with multiple input and weight matrices; otherwise provide group_list.";
  }
}

int32_t CheckValidation(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos, bool tensor_group_list) {
  const auto inputs = GetInputs(primitive, input_infos, tensor_group_list);
  CheckFourBitRepresentation(primitive, input_infos, inputs, tensor_group_list);
  const auto split_item = GetOptionalInt(input_infos[kSplitItemIndex], 0);
  CheckSplitItem(primitive, split_item);
  bool need_retry = !split_item.has_value();
  std::optional<int64_t> group_type;
  if (tensor_group_list) {
    group_type = GetGroupType(primitive, input_infos, tensor_group_list);
    if (!group_type.has_value()) {
      need_retry = true;
    } else {
      CheckGroupType(primitive, group_type);
    }
  }
  CheckGroupListShape(primitive, input_infos, tensor_group_list);
  CheckGroupListNoneMultipleOutputs(primitive, input_infos, inputs, split_item, group_type, tensor_group_list);
  CheckGroupListNoneActivation(primitive, input_infos, tensor_group_list);
  CheckTuningConfig(primitive, input_infos, inputs, tensor_group_list);
  CheckGroupListNoneCombinedOutputs(primitive, input_infos, inputs, split_item, group_type, tensor_group_list);
  if (split_item.has_value() && split_item.value() < kKGroup) {
    CheckMultipleOutputCounts(primitive, inputs);
  }
  return need_retry ? OP_CHECK_RETRY : OP_CHECK_SUCCESS;
}

ShapeArray InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos, bool tensor_group_list) {
  const auto inputs = GetInputs(primitive, input_infos, tensor_group_list);
  const auto split_item = GetOptionalInt(input_infos[kSplitItemIndex], 0);
  const auto group_type = GetGroupType(primitive, input_infos, tensor_group_list);
  if (!split_item.has_value() || !group_type.has_value()) {
    return {{abstract::Shape::kShapeRankAny}};
  }
  if (split_item.value() >= kKGroup) {
    return InferSingleOutput(primitive, input_infos, inputs, tensor_group_list, group_type.value());
  }
  CheckMultipleOutputCounts(primitive, inputs);
  if ((tensor_group_list && group_type.value() == kKGroup) || inputs.group_count != 0) {
    return InferGroupedOutputs(primitive, input_infos, inputs, tensor_group_list, group_type.value());
  }
  return InferSeparateOutputs(inputs, tensor_group_list);
}

TypeIdList InferType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos, bool tensor_group_list) {
  const auto x = GetTensorSequence(primitive, input_infos[kXIndex], "x");
  auto output_type = x[kIndex0]->GetType();
  const auto output_dtype_index = tensor_group_list ? kTensorOutputDtypeIndex : kListOutputDtypeIndex;
  if (!input_infos[output_dtype_index]->IsNone()) {
    const auto output_dtype = input_infos[output_dtype_index]->GetScalarValue<int64_t>();
    if (output_dtype.has_value()) {
      output_type = static_cast<TypeId>(output_dtype.value());
    }
  }
  return TypeIdList(InferShape(primitive, input_infos, tensor_group_list).size(), output_type);
}
}  // namespace npu_grouped_matmul

ShapeArray NpuGroupedMatmulFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                const InferInfoPtrList &input_infos) const {
  return npu_grouped_matmul::InferShape(primitive, input_infos, true);
}

TypeIdList NpuGroupedMatmulFuncImpl::InferType(const PrimitivePtr &primitive,
                                               const InferInfoPtrList &input_infos) const {
  return npu_grouped_matmul::InferType(primitive, input_infos, true);
}

int32_t NpuGroupedMatmulFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                                  const InferInfoPtrList &input_infos) const {
  return npu_grouped_matmul::CheckValidation(primitive, input_infos, true);
}
}  // namespace mindspore::ops
