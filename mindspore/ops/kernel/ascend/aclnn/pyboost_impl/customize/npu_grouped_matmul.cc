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

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_grouped_matmul.h"

#include <algorithm>
#include <memory>
#include <numeric>
#include <vector>

#include "include/pynative/utils/pyboost/infer_output.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/aclnn_tensor_wrapper.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"
#include "view/view_strides_calculator.h"

namespace mindspore::kernel::pyboost {
namespace {
constexpr int64_t kKGroup = 2;
constexpr int64_t kInt4PerByte = 2;
constexpr int64_t kPackedInt4PerInt32 = 8;

bool IsAclnnAvailable(const char *execute, const char *workspace) {
  return device::ascend::GetOpApiFunc(execute) != nullptr && device::ascend::GetOpApiFunc(workspace) != nullptr;
}

std::vector<TensorPtr> TensorList(const std::optional<ValueTuplePtr> &values) {
  return values.has_value() ? ConvertValueTupleToVector<TensorPtr>(values.value()) : std::vector<TensorPtr>{};
}

std::vector<int64_t> IntList(const std::optional<ValueTuplePtr> &values) {
  return values.has_value() ? ConvertValueTupleToVector<int64_t>(values.value()) : std::vector<int64_t>{};
}

int64_t IntValue(const std::optional<Int64ImmPtr> &value, int64_t default_value = 0) {
  return value.has_value() ? GetValue<int64_t>(value.value()) : default_value;
}

aclDataType TensorListType(const std::vector<TensorPtr> &values, const std::optional<Int64ImmPtr> &dtype,
                           aclDataType empty_type) {
  if (dtype.has_value()) {
    return device::ascend::AclConverter::ConvertType(static_cast<TypeId>(GetValue<int64_t>(dtype.value())));
  }
  return values.empty() ? empty_type : device::ascend::AclConverter::ConvertType(values[kIndex0]->data_type());
}

bool IsTransposed(const TensorPtr &tensor) {
  const auto &shape = tensor->shape();
  const auto &stride = tensor->stride();
  const auto rank = shape.size();
  return rank >= kIndex2 && stride.size() == rank && stride[rank - kIndex2] == 1 &&
         stride[rank - kIndex1] == shape[rank - kIndex2];
}

std::vector<int64_t> ReadGroupEnds(const TensorPtr &group_list) {
  // Upstream only reads group values when allocating multiple M-group outputs.
  // Its scalar item() reads require 1D metadata, even for nonzero group_list_type.
  if (group_list->shape().size() != kIndex1) {
    MS_EXCEPTION(ValueError) << "For 'npu_grouped_matmul', multiple M-group outputs require 1D group_list.";
  }
  auto host = group_list->cpu();
  const auto count = host->shape()[kIndex0];
  if (count == 0) {
    return {};
  }
  const auto *data = static_cast<const int64_t *>(host->data_c());
  MS_EXCEPTION_IF_NULL(data);
  const auto stride = host->stride()[kIndex0];
  const auto offset = SizeToLong(host->storage_offset());
  std::vector<int64_t> ends;
  ends.reserve(LongToSize(count));
  for (int64_t i = 0; i < count; ++i) {
    ends.push_back(data[offset + i * stride]);
  }
  return ends;
}

void SetMultipleShapes(const std::vector<TensorPtr> &x, const std::vector<TensorPtr> &weight,
                       const std::vector<int64_t> &group_ends, bool tensor_overload, int64_t group_type,
                       const std::vector<TensorPtr> &outputs) {
  const bool single_weight = tensor_overload && weight.size() == kIndex1 && weight[kIndex0]->shape().size() == kIndex3;
  int64_t previous = 0;
  for (size_t i = 0; i < outputs.size(); ++i) {
    const auto &w_shape = weight.at(single_weight ? kIndex0 : i)->shape();
    auto n = tensor_overload ? w_shape.back() : w_shape[kIndex1];
    if (tensor_overload && weight.at(single_weight ? kIndex0 : i)->data_type() == kNumberTypeInt4) {
      n *= kInt4PerByte;
    }
    ShapeVector shape;
    if (tensor_overload && group_type == kKGroup) {
      shape = {x[kIndex0]->shape()[kIndex0], n};
    } else if (!group_ends.empty()) {
      const auto current = group_ends.at(i);
      if (current < previous) {
        MS_EXCEPTION(ValueError) << "For 'npu_grouped_matmul', group_list must be nonnegative and nondecreasing.";
      }
      shape = {current - previous, n};
      previous = current;
    } else {
      shape = x.at(i)->shape();
      shape.back() = n;
    }
    (void)outputs[i]->set_shape(shape);
  }
}

void SetSingleShape(const std::vector<TensorPtr> &x, const std::vector<TensorPtr> &weight, int64_t group_count,
                    bool tensor_overload, int64_t group_type, const std::vector<TensorPtr> &outputs) {
  const auto m = std::accumulate(x.begin(), x.end(), int64_t{0}, [](int64_t total, const TensorPtr &tensor) {
    return total + tensor->shape()[kIndex0];
  });
  auto n = tensor_overload ? weight[kIndex0]->shape().back() : weight[kIndex0]->shape()[kIndex1];
  if (tensor_overload) {
    const auto w_type = weight[kIndex0]->data_type();
    if (w_type == kNumberTypeInt4) {
      n *= kInt4PerByte;
    }
    const bool packed_int32 = w_type == kNumberTypeInt32;
    const bool packed_float32 = w_type == kNumberTypeFloat32 && w_type != x[kIndex0]->data_type();
    if ((x.size() > kIndex1 || group_type == kKGroup)
          ? packed_int32
          : ((packed_int32 || packed_float32) && !IsTransposed(weight[0]))) {
      n *= kPackedInt4PerInt32;
    }
  }
  ShapeVector shape{m, n};
  if (tensor_overload && x.size() == kIndex1 && group_type == kKGroup) {
    shape.insert(shape.begin(), group_count);
  }
  (void)outputs[kIndex0]->set_shape(shape);
}

void SetTensorOutputShapes(const std::vector<TensorPtr> &x, const std::vector<TensorPtr> &weight,
                           const std::optional<TensorPtr> &group_list, int64_t split_item, int64_t group_type,
                           const std::vector<TensorPtr> &outputs) {
  if (!group_list.has_value()) {
    // group_list=None describes independent products; ACLNN receives an empty group tensor.
    const bool single_weight = weight.size() == kIndex1 && weight[kIndex0]->shape().size() == kIndex3;
    if (split_item < kKGroup) {
      if (MS_UNLIKELY(group_type != -1)) {
        MS_EXCEPTION(ValueError) << "For 'npu_grouped_matmul', group_list=None with split_item 0 or 1 supports "
                                    "only group_type=-1.";
      }
      if (MS_UNLIKELY(single_weight)) {
        MS_EXCEPTION(ValueError) << "For 'npu_grouped_matmul', group_list=None with split_item 0 or 1 does not "
                                    "support a single 3-D stacked weight; provide group_list or separate weights.";
      }
      SetMultipleShapes(x, weight, {}, true, -1, outputs);
      return;
    }
    const bool all_x_2d =
      std::all_of(x.begin(), x.end(), [](const TensorPtr &t) { return t->shape().size() == kIndex2; });
    if (group_type == 0 && x.size() > kIndex1 && weight.size() > kIndex1 && !single_weight && all_x_2d) {
      SetSingleShape(x, weight, 0, true, group_type, outputs);
      return;
    }
    if (MS_UNLIKELY(group_type == 0 && x.size() > kIndex1 && weight.size() > kIndex1 && !single_weight)) {
      MS_EXCEPTION(ValueError) << "For 'npu_grouped_matmul', group_list=None with split_item >= 2 supports only "
                                  "2-D x matrices.";
    }
    MS_EXCEPTION(ValueError) << "For 'npu_grouped_matmul', group_list=None with split_item >= 2 is supported only "
                                "for group_type=0 with multiple input and weight matrices; otherwise provide "
                                "group_list.";
  }
  const auto &group_shape = group_list.value()->shape();
  if (MS_UNLIKELY(group_shape.empty() ||
                  std::any_of(group_shape.begin(), group_shape.end(), [](int64_t dim) { return dim == 0; }))) {
    MS_EXCEPTION(ValueError) << "For 'npu_grouped_matmul', a Tensor group_list must be non-empty; use None or "
                                "group_list=[] for independent products.";
  }
  const auto group_count = group_shape[kIndex0];
  if (split_item < kKGroup) {
    const auto ends = group_type == kKGroup ? std::vector<int64_t>{} : ReadGroupEnds(group_list.value());
    SetMultipleShapes(x, weight, ends, true, group_type, outputs);
  } else {
    SetSingleShape(x, weight, group_count, true, group_type, outputs);
  }
}

std::vector<TensorPtr> UnpackNativeInt4Shape(const std::vector<TensorPtr> &weight) {
  std::vector<TensorPtr> result;
  for (const auto &tensor : weight) {
    if (tensor->data_type() != kNumberTypeInt4) {
      result.push_back(tensor);
      continue;
    }
    if (!tensor->is_contiguous()) {
      MS_EXCEPTION(ValueError) << "For 'npu_grouped_matmul', noncontiguous native int4 weight is not supported.";
    }
    auto view = std::make_shared<Tensor>(*tensor);
    auto shape = tensor->shape();
    shape.back() *= kInt4PerByte;
    (void)view->set_shape(shape);
    const auto &storage = tensor->storage_info();
    if (storage != nullptr) {
      auto storage_shape = storage->ori_shape;
      if (storage_shape.empty()) {
        storage_shape.push_back(kInt4PerByte);
      } else {
        storage_shape.back() *= kInt4PerByte;
      }
      // The shared ACL wrapper reads this view's strides, offset and storage shape.
      // All describe logical INT4 elements; the original tensor stores packed bytes.
      view->set_storage_info(std::make_shared<TensorStorageInfo>(
        shape, ops::GetOriStrides(shape), storage->storage_offset * LongToSize(kInt4PerByte), storage_shape,
        ops::GetOriStrides(storage_shape), true));
    }
    result.push_back(view);
  }
  return result;
}
std::vector<int64_t> CheckGroupedMatmulActivationAndTuning(const std::optional<TensorPtr> &group_list,
                                                           int64_t activation,
                                                           const std::optional<ValueTuplePtr> &tuning_config,
                                                           const std::vector<TensorPtr> &xs) {
  if (!group_list.has_value() && activation != 0) {
    MS_EXCEPTION(ValueError) << "For 'npu_grouped_matmul', group_list=None does not support act_type=" << activation
                             << "; provide group_list.";
  }
  const auto tuning = IntList(tuning_config);
  if (tuning.empty()) {
    return tuning;
  }
  int64_t max_rows = 0;
  for (const auto &input_tensor : xs) {
    const auto &shape = input_tensor->shape();
    if (shape.size() < kIndex2) {
      max_rows = -1;
      break;
    }
    max_rows = std::max(max_rows, shape[shape.size() - kIndex2]);
  }
  if (MS_UNLIKELY(tuning[kIndex0] < 0 || (max_rows >= 0 && tuning[kIndex0] > max_rows))) {
    MS_EXCEPTION(ValueError) << "For 'npu_grouped_matmul', tuning_config[0] must be in [0, max x rows], but got "
                             << tuning[kIndex0] << " (max x rows " << max_rows << ").";
  }
  return tuning;
}

std::vector<TensorPtr> RunLegacyGroupedMatmul(
  const std::vector<TensorPtr> &xs, const std::vector<TensorPtr> &weights, const std::vector<TensorPtr> &biases,
  const std::vector<TensorPtr> &scales, const std::vector<TensorPtr> &offsets,
  const std::vector<TensorPtr> &anti_scales, const std::vector<TensorPtr> &anti_offsets,
  const std::optional<TensorPtr> &group_list, int64_t split, const std::vector<TensorPtr> &outputs) {
  if (group_list.has_value()) {
    MS_EXCEPTION(ValueError) << "For 'npu_grouped_matmul', this CANN version requires integer-list group_list.";
  }
  if (split < kKGroup) {
    SetMultipleShapes(xs, weights, {}, false, -1, outputs);
  } else {
    SetSingleShape(xs, weights, 0, false, -1, outputs);
  }
  TensorToDevice(xs, weights, biases, scales, offsets, anti_scales, anti_offsets);
  TensorMalloc(outputs);
  const std::vector<int64_t> empty_groups;
  DISPATCH_ACLNN(aclnnGroupedMatmul, xs, weights, biases, scales, offsets, anti_scales, anti_offsets, empty_groups,
                 split, outputs);
  return outputs;
}

std::vector<TensorPtr> RunWeightNzGroupedMatmul(
  const device::ascend::AclTensorListWrapper &x_wrapper, const device::ascend::AclTensorListWrapper &weight_wrapper,
  const std::vector<TensorPtr> &biases, const std::vector<TensorPtr> &scales,
  const device::ascend::AclTensorListWrapper &scale_wrapper, const std::vector<TensorPtr> &offsets,
  const std::vector<TensorPtr> &anti_scales, const std::vector<TensorPtr> &anti_offsets,
  const device::ascend::AclTensorListWrapper &token_wrapper, const std::optional<TensorPtr> &group_list,
  const std::vector<TensorPtr> &act_inputs, const std::vector<TensorPtr> &act_scales,
  const std::vector<TensorPtr> &act_offsets, int64_t split, int64_t grouping, int64_t list_type, int64_t activation,
  const std::vector<int64_t> &tuning, const std::vector<TensorPtr> &outputs) {
  if (!IsAclnnAvailable("aclnnGroupedMatmulWeightNz", "aclnnGroupedMatmulWeightNzGetWorkspaceSize")) {
    MS_EXCEPTION(ValueError) << "For 'npu_grouped_matmul', FRACTAL_NZ weights require a newer CANN version.";
  }
  const auto anti_type = !anti_scales.empty() && anti_scales[0]->data_type() == kNumberTypeUInt8
                           ? ACL_FLOAT8_E8M0
                           : TensorListType(anti_scales, std::nullopt, ACL_FLOAT16);
  device::ascend::AclTensorListWrapper anti_wrapper = {anti_scales, anti_type};
  const bool a8w4 = x_wrapper.dtype == ACL_INT8 && weight_wrapper.dtype == ACL_INT32 &&
                    (scale_wrapper.dtype == ACL_UINT64 || scale_wrapper.dtype == ACL_INT64) && !scales.empty();
  const int64_t quant_group_size = a8w4 && offsets.empty() ? 256 : 0;
  std::vector<TensorPtr> activation_out;
  std::vector<TensorPtr> dynamic_scale_out;
  DISPATCH_ACLNN(aclnnGroupedMatmulWeightNz, x_wrapper, weight_wrapper, biases, scale_wrapper, offsets, anti_wrapper,
                 anti_offsets, token_wrapper, group_list, act_inputs, act_scales, act_offsets, split, grouping,
                 list_type, activation, tuning, quant_group_size, outputs, activation_out, dynamic_scale_out);
  return outputs;
}

std::vector<TensorPtr> RunGroupedMatmulV4OrV5(
  const std::vector<TensorPtr> &xs, const std::optional<Int64ImmPtr> &x_dtype,
  const std::optional<Int64ImmPtr> &weight_dtype, const device::ascend::AclTensorListWrapper &x_wrapper,
  const device::ascend::AclTensorListWrapper &weight_wrapper, const std::vector<TensorPtr> &biases,
  const device::ascend::AclTensorListWrapper &scale_wrapper, const std::vector<TensorPtr> &offsets,
  const std::vector<TensorPtr> &anti_scales, const std::vector<TensorPtr> &anti_offsets,
  const device::ascend::AclTensorListWrapper &token_wrapper, const std::optional<TensorPtr> &group_list,
  const std::vector<TensorPtr> &act_inputs, const std::vector<TensorPtr> &act_scales,
  const std::vector<TensorPtr> &act_offsets, int64_t split, int64_t grouping, int64_t list_type, int64_t activation,
  const std::vector<int64_t> &tuning, const std::vector<TensorPtr> &outputs) {
  static const bool has_v5 = IsAclnnAvailable("aclnnGroupedMatmulV5", "aclnnGroupedMatmulV5GetWorkspaceSize");
  const auto x_type = xs[kIndex0]->data_type();
  const bool use_v5 = has_v5 && x_type != kNumberTypeFloat8E4M3FN && x_type != kNumberTypeFloat8E5M2 &&
                      !x_dtype.has_value() && !weight_dtype.has_value();
  std::vector<TensorPtr> activation_out;
  std::vector<TensorPtr> dynamic_scale_out;
  if (use_v5) {
    DISPATCH_ACLNN(aclnnGroupedMatmulV5, x_wrapper, weight_wrapper, biases, scale_wrapper, offsets, anti_scales,
                   anti_offsets, token_wrapper, group_list, act_inputs, act_scales, act_offsets, split, grouping,
                   list_type, activation, tuning, outputs, activation_out, dynamic_scale_out);
  } else {
    DISPATCH_ACLNN(aclnnGroupedMatmulV4, x_wrapper, weight_wrapper, biases, scale_wrapper, offsets, anti_scales,
                   anti_offsets, token_wrapper, group_list, act_inputs, act_scales, act_offsets, split, grouping,
                   list_type, activation, outputs, activation_out, dynamic_scale_out);
  }
  return outputs;
}
}  // namespace

std::vector<tensor::TensorPtr> NpuGroupedMatmulAscendCustomize(
  const ValueTuplePtr &x, const ValueTuplePtr &weight, const std::optional<ValueTuplePtr> &bias,
  const std::optional<ValueTuplePtr> &scale, const std::optional<ValueTuplePtr> &offset,
  const std::optional<ValueTuplePtr> &antiquant_scale, const std::optional<ValueTuplePtr> &antiquant_offset,
  const std::optional<ValueTuplePtr> &per_token_scale, const std::optional<TensorPtr> &group_list,
  const std::optional<ValueTuplePtr> &activation_input, const std::optional<ValueTuplePtr> &activation_quant_scale,
  const std::optional<ValueTuplePtr> &activation_quant_offset, const std::optional<Int64ImmPtr> &split_item,
  const std::optional<Int64ImmPtr> &group_type, const std::optional<Int64ImmPtr> &group_list_type,
  const std::optional<Int64ImmPtr> &act_type, const std::optional<ValueTuplePtr> &tuning_config,
  const std::optional<Int64ImmPtr> &output_dtype, const std::optional<Int64ImmPtr> &x_dtype,
  const std::optional<Int64ImmPtr> &weight_dtype, const std::optional<Int64ImmPtr> &scale_dtype,
  const std::optional<Int64ImmPtr> &per_token_scale_dtype) {
  auto outputs = InferDynamicOutput(
    prim::kPrimNpuGroupedMatmul, x, weight, bias, scale, offset, antiquant_scale, antiquant_offset, per_token_scale,
    group_list, activation_input, activation_quant_scale, activation_quant_offset, split_item, group_type,
    group_list_type, act_type, tuning_config, output_dtype, x_dtype, weight_dtype, scale_dtype, per_token_scale_dtype);
  auto xs = ConvertValueTupleToVector<TensorPtr>(x);
  auto weights = ConvertValueTupleToVector<TensorPtr>(weight);
  auto biases = TensorList(bias);
  auto scales = TensorList(scale);
  auto offsets = TensorList(offset);
  auto anti_scales = TensorList(antiquant_scale);
  auto anti_offsets = TensorList(antiquant_offset);
  auto token_scales = TensorList(per_token_scale);
  auto act_inputs = TensorList(activation_input);
  auto act_scales = TensorList(activation_quant_scale);
  auto act_offsets = TensorList(activation_quant_offset);
  const auto split = IntValue(split_item);
  const auto grouping = IntValue(group_type, -1);
  const auto list_type = IntValue(group_list_type);
  const auto activation = IntValue(act_type);
  const auto tuning = CheckGroupedMatmulActivationAndTuning(group_list, activation, tuning_config, xs);

  static const bool has_v4 = IsAclnnAvailable("aclnnGroupedMatmulV4", "aclnnGroupedMatmulV4GetWorkspaceSize");
  if (!has_v4) {
    return RunLegacyGroupedMatmul(xs, weights, biases, scales, offsets, anti_scales, anti_offsets, group_list, split,
                                  outputs);
  }

  SetTensorOutputShapes(xs, weights, group_list, split, grouping, outputs);
  TensorToDevice(xs, weights, biases, scales, offsets, anti_scales, anti_offsets, token_scales, group_list, act_inputs,
                 act_scales, act_offsets);
  // Descriptor views must share the Ascend address created for the original inputs.
  const auto native_weights = UnpackNativeInt4Shape(weights);
  TensorMalloc(outputs);
  const device::ascend::AclTensorListWrapper x_wrapper = {xs, TensorListType(xs, x_dtype, ACL_DT_UNDEFINED)};
  const device::ascend::AclTensorListWrapper weight_wrapper = {native_weights,
                                                               TensorListType(weights, weight_dtype, ACL_DT_UNDEFINED)};
  const device::ascend::AclTensorListWrapper scale_wrapper = {scales, TensorListType(scales, scale_dtype, ACL_UINT64)};
  const device::ascend::AclTensorListWrapper token_wrapper = {
    token_scales, TensorListType(token_scales, per_token_scale_dtype, ACL_FLOAT)};
  if (weights[kIndex0]->format() == Format::FRACTAL_NZ) {
    return RunWeightNzGroupedMatmul(x_wrapper, weight_wrapper, biases, scales, scale_wrapper, offsets, anti_scales,
                                    anti_offsets, token_wrapper, group_list, act_inputs, act_scales, act_offsets, split,
                                    grouping, list_type, activation, tuning, outputs);
  }
  return RunGroupedMatmulV4OrV5(xs, x_dtype, weight_dtype, x_wrapper, weight_wrapper, biases, scale_wrapper, offsets,
                                anti_scales, anti_offsets, token_wrapper, group_list, act_inputs, act_scales,
                                act_offsets, split, grouping, list_type, activation, tuning, outputs);
}

std::vector<tensor::TensorPtr> NpuGroupedMatmulListAscendCustomize(
  const ValueTuplePtr &x, const ValueTuplePtr &weight, const std::optional<ValueTuplePtr> &bias,
  const std::optional<ValueTuplePtr> &scale, const std::optional<ValueTuplePtr> &offset,
  const std::optional<ValueTuplePtr> &antiquant_scale, const std::optional<ValueTuplePtr> &antiquant_offset,
  const std::optional<ValueTuplePtr> &per_token_scale, const std::optional<ValueTuplePtr> &group_list,
  const std::optional<ValueTuplePtr> &activation_input, const std::optional<ValueTuplePtr> &activation_quant_scale,
  const std::optional<ValueTuplePtr> &activation_quant_offset, const std::optional<Int64ImmPtr> &split_item,
  const std::optional<Int64ImmPtr> &group_type, const std::optional<Int64ImmPtr> &group_list_type,
  const std::optional<Int64ImmPtr> &act_type, const std::optional<Int64ImmPtr> &output_dtype) {
  auto outputs =
    InferDynamicOutput(prim::kPrimNpuGroupedMatmulList, x, weight, bias, scale, offset, antiquant_scale,
                       antiquant_offset, per_token_scale, group_list, activation_input, activation_quant_scale,
                       activation_quant_offset, split_item, group_type, group_list_type, act_type, output_dtype);
  auto xs = ConvertValueTupleToVector<TensorPtr>(x);
  auto weights = ConvertValueTupleToVector<TensorPtr>(weight);
  auto biases = TensorList(bias);
  auto scales = TensorList(scale);
  auto offsets = TensorList(offset);
  auto anti_scales = TensorList(antiquant_scale);
  auto anti_offsets = TensorList(antiquant_offset);
  const auto groups = IntList(group_list);
  const auto split = IntValue(split_item);
  if (split < kKGroup) {
    SetMultipleShapes(xs, weights, groups, false, -1, outputs);
  } else {
    SetSingleShape(xs, weights, SizeToLong(groups.size()), false, -1, outputs);
  }
  TensorToDevice(xs, weights, biases, scales, offsets, anti_scales, anti_offsets);
  TensorMalloc(outputs);
  DISPATCH_ACLNN(aclnnGroupedMatmul, xs, weights, biases, scales, offsets, anti_scales, anti_offsets, groups, split,
                 outputs);
  return outputs;
}
}  // namespace mindspore::kernel::pyboost
