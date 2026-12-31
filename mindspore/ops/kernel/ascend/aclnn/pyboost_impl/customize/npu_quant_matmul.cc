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

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_quant_matmul.h"
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "include/backend/common/ms_device_shape_transfer.h"
#include "include/utils/pynative/variable.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/acl_ir/acl_convert.h"
#include "kernel/ascend/aclnn/pyboost_impl/aclnn_tensor_wrapper.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"

namespace mindspore::kernel::pyboost {
namespace {
using device::ascend::AclTensorWrapper;
using OptionalTensor = std::optional<tensor::TensorPtr>;
constexpr size_t kMatrixDims = 2;
constexpr size_t kMxScaleDims = 3;
constexpr int64_t kDtypeBase = 256;

int64_t GroupCode(const std::optional<ValueTuplePtr> &groups) {
  const auto values = ConvertValueTupleToVector<int64_t>(groups);
  if (values.empty()) {
    return 0;
  }
  constexpr size_t kAxes = 3;
  constexpr int64_t kMaxGroup = 65535;
  constexpr int64_t kBits = 16;
  if (values.size() != kAxes) {
    MS_LOG(EXCEPTION) << "For 'NpuQuantMatmul', group_sizes must be empty or contain three elements.";
  }
  int64_t packed = 0;
  for (auto value : values) {
    if (value < 0 || value > kMaxGroup) {
      MS_LOG(EXCEPTION) << "For 'NpuQuantMatmul', each group size must be in [0, 65535].";
    }
    packed = (packed << kBits) | value;
  }
  return packed;
}

aclDataType DescriptorType(const tensor::TensorPtr &tensor, const std::optional<Int64ImmPtr> &hint) {
  const auto type = tensor->data_type();
  const auto actual = device::ascend::AclConverter::ConvertType(type);
  if (!hint.has_value()) {
    return actual;
  }
  const auto code = GetValue<int64_t>(hint.value());
  if (code < kDtypeBase || code > kDtypeBase + ACL_FLOAT4_E1M2) {
    MS_LOG(EXCEPTION) << "For 'NpuQuantMatmul', invalid input dtype code " << code << ".";
  }
  const auto requested = static_cast<aclDataType>(code - kDtypeBase);
  if (requested == actual) {
    return requested;
  }
  // A byte carrier holds one 8-bit value or two 4-bit values. Do not reinterpret wider buffers as byte arrays.
  const bool byte = type == kNumberTypeUInt8 || type == kNumberTypeInt8;
  const bool low_bit = requested == ACL_HIFLOAT8 || requested == ACL_FLOAT8_E5M2 || requested == ACL_FLOAT8_E4M3FN ||
                       requested == ACL_FLOAT8_E8M0 || requested == ACL_FLOAT4_E2M1 || requested == ACL_FLOAT4_E1M2;
  if (!byte || !low_bit) {
    MS_LOG(EXCEPTION) << "For 'NpuQuantMatmul', dtype override " << code << " is incompatible with " << type << ".";
  }
  return requested;
}

tensor::TensorPtr Allocate(const ShapeVector &shape, TypeId type) {
  auto value = std::make_shared<tensor::Tensor>(type, shape);
  TensorMalloc(value);
  return value;
}

tensor::TensorPtr QuantParameters(const tensor::TensorPtr &scale, const OptionalTensor &offset) {
  auto shape = scale->shape();
  if (shape.size() == 1 && offset.has_value()) {
    const auto &other = offset.value()->shape();
    if (other.empty()) {
      MS_LOG(EXCEPTION) << "For 'NpuQuantMatmul', offset must have at least one dimension.";
    }
    if (shape.front() <= other.front()) {
      shape = other;
    }
  }
  auto params = Allocate(shape, kNumberTypeInt64);
  static const bool use_v3 = device::ascend::GetOpApiFunc("aclnnTransQuantParamV3") != nullptr &&
                             device::ascend::GetOpApiFunc("aclnnTransQuantParamV3GetWorkspaceSize") != nullptr;
  if (use_v3) {
    const int64_t round_mode = 0;
    DISPATCH_ACLNN(aclnnTransQuantParamV3, scale, offset, round_mode, params);
  } else {
    DISPATCH_ACLNN(aclnnTransQuantParamV2, scale, offset, params);
  }
  return params;
}

// PyNative views keep the original format on the base tensor. The live address
// and logical strides belong to the view. Keep the caller's tensor unchanged.
tensor::TensorPtr WeightLayout(const tensor::TensorPtr &value) {
  const auto meta = pynative::autograd::impl::GetViewAutogradMetaImpl(value);
  const auto &base = meta ? meta->view_info().base() : value;
  if (!base || base->format() != Format::FRACTAL_NZ) {
    return value;
  }
  const auto &shape = base->shape();
  const auto rank = shape.size();
  if (rank < kMatrixDims || value->shape().size() != rank || value->storage_offset() != 0) {
    MS_LOG(EXCEPTION) << "For 'NpuQuantMatmul', NZ tensors require a full matrix or its last-two-axis transpose.";
  }
  auto logical = shape;
  auto strides = base->stride();
  if (logical != value->shape() || strides != value->stride()) {
    std::swap(logical[rank - kMatrixDims], logical.back());
    std::swap(strides[rank - kMatrixDims], strides.back());
    if (logical != value->shape() || strides != value->stride()) {
      MS_LOG(EXCEPTION) << "For 'NpuQuantMatmul', the NZ view is not a matrix transpose.";
    }
  }
  const auto &info = base->storage_info();
  const auto storage = info ? info->ori_shape : trans::TransShapeToDevice(shape, kOpFormat_FRAC_NZ, base->data_type());
  auto described = std::make_shared<tensor::Tensor>(*value);
  described->set_format(Format::FRACTAL_NZ);
  described->set_storage_info(
    std::make_shared<TensorStorageInfo>(logical, strides, storage, base->stride(), value->is_contiguous()));
  return described;
}

bool MatrixTransposed(const tensor::TensorPtr &value, size_t axis) {
  const auto stride = value->stride();
  return stride.at(axis + 1) == stride.at(axis) * value->shape().at(axis);
}

void CheckScaleLayout(const tensor::TensorPtr &value, const tensor::TensorPtr &scale, size_t scale_axis,
                      const char *inputs) {
  const auto &shape = value->shape();
  const auto &s = scale->shape();
  if (s.size() < scale_axis + kMatrixDims) {
    return;
  }
  const auto axis = shape.size() - kMatrixDims;
  if ((shape[axis] == 1 && shape.back() == 1) || (s[scale_axis] == 1 && s[scale_axis + 1] == 1)) {
    return;
  }
  if (MatrixTransposed(value, axis) != MatrixTransposed(scale, scale_axis)) {
    MS_LOG(EXCEPTION) << "For 'NpuQuantMatmul', Input " << inputs << " tensor's transpose must match.";
  }
}

void CheckLayouts(const tensor::TensorPtr &x1, const tensor::TensorPtr &x2, const AclTensorWrapper &a_scale,
                  const tensor::TensorPtr &scale) {
  const auto left_rank = a_scale.tensor->shape().size();
  const auto right_rank = scale->shape().size();
  const bool mx = a_scale.dtype == ACL_FLOAT8_E8M0;
  if (left_rank < kMatrixDims || right_rank < kMatrixDims ||
      (!mx && (left_rank != x1->shape().size() || right_rank != x2->shape().size()))) {
    return;
  }
  const auto left_axis = mx ? (left_rank > kMatrixDims ? left_rank - kMxScaleDims : 0) : left_rank - kMatrixDims;
  const auto right_axis = mx ? (right_rank > kMatrixDims ? right_rank - kMxScaleDims : 0) : right_rank - kMatrixDims;
  CheckScaleLayout(x1, a_scale.tensor, left_axis, "x1 tensor and pertoken_scale");
  if (!mx || scale->format() != Format::FRACTAL_NZ) {
    CheckScaleLayout(x2, scale, right_axis, "x2 tensor and scale");
  }
}

void CheckPackedStorage(const AclTensorWrapper &a, const AclTensorWrapper &b) {
  // The ACL descriptor expands N for a unit last stride. A byte hint alone cannot select the A8W4 infer path.
  if (a.dtype == ACL_FLOAT8_E4M3FN && b.dtype == ACL_FLOAT4_E2M1 && b.tensor->stride().back() == 1 &&
      (a.tensor->data_type() != kNumberTypeFloat8E4M3FN || b.tensor->data_type() != kNumberTypeUInt8)) {
    MS_LOG(EXCEPTION) << "For 'NpuQuantMatmul', FP4 weights packed along N require float8_e4m3fn x1 and uint8 x2.";
  }
}

bool ConvertScale(TypeId left, TypeId right, TypeId result, bool explicit_left) {
  const bool mixed = (left == kNumberTypeInt8 && right == kNumberTypeInt32) ||
                     (left == kNumberTypeFloat8E4M3FN && right == kNumberTypeFloat32);
  const bool enhanced = explicit_left || (left != kNumberTypeInt8 && left != kNumberTypeInt32) || mixed;
  return result != kNumberTypeInt32 && (result != kNumberTypeBFloat16 || enhanced);
}
}  // namespace

tensor::TensorPtr NpuQuantMatmulAscendCustomize(
  const tensor::TensorPtr &x1, const tensor::TensorPtr &x2, const tensor::TensorPtr &scale,
  const std::optional<tensor::TensorPtr> &offset, const std::optional<tensor::TensorPtr> &pertoken_scale,
  const std::optional<tensor::TensorPtr> &bias, const std::optional<Int64ImmPtr> &output_dtype,
  const std::optional<Int64ImmPtr> &x1_dtype, const std::optional<Int64ImmPtr> &x2_dtype,
  const std::optional<Int64ImmPtr> &pertoken_scale_dtype, const std::optional<Int64ImmPtr> &scale_dtype,
  const std::optional<ValueTuplePtr> &group_sizes, const std::optional<tensor::TensorPtr> &y_scale) {
  const auto weight = WeightLayout(x2);
  const auto weight_scale = WeightLayout(scale);
  const bool nz = weight->format() == Format::FRACTAL_NZ;
  if (!nz && weight_scale->format() == Format::FRACTAL_NZ) {
    MS_LOG(EXCEPTION) << "For 'NpuQuantMatmul', ScaleNZ requires x2 in WeightNZ format.";
  }
  const auto group = GroupCode(group_sizes);
  auto output = InferOutput<1>(prim::kPrimNpuQuantMatmul, x1, x2, scale, offset, pertoken_scale, bias, output_dtype,
                               x1_dtype, x2_dtype, pertoken_scale_dtype, scale_dtype, group_sizes, y_scale);
  const auto out_type = output->data_type();
  const auto left = x1->data_type();
  const auto right = x2->data_type();
  const bool int_mixed = left == kNumberTypeInt8 && right == kNumberTypeInt32;
  const bool fp_mixed = left == kNumberTypeFloat8E4M3FN && right == kNumberTypeFloat32;
  const AclTensorWrapper a{x1, DescriptorType(x1, x1_dtype)};
  const AclTensorWrapper b{weight, DescriptorType(x2, x2_dtype)};
  CheckPackedStorage(a, b);
  AclTensorWrapper b_scale{weight_scale, DescriptorType(scale, scale_dtype)};
  std::optional<AclTensorWrapper> a_scale;
  if (pertoken_scale.has_value()) {
    a_scale = AclTensorWrapper{pertoken_scale.value(), DescriptorType(pertoken_scale.value(), pertoken_scale_dtype)};
    if (!int_mixed && !fp_mixed) {
      CheckLayouts(x1, weight, a_scale.value(), weight_scale);
    }
  }
  TensorToDevice(x1, x2, scale, offset, pertoken_scale, bias, y_scale);
  TensorMalloc(output);
  const bool convert_scale = scale->data_type() == kNumberTypeFloat32 && !pertoken_scale.has_value() &&
                             ConvertScale(left, right, out_type, x1_dtype.has_value());
  if (convert_scale) {
    b_scale = AclTensorWrapper{QuantParameters(scale, offset), ACL_INT64};
  }
  const auto result_type =
    output_dtype.has_value() ? static_cast<TypeId>(GetValue<int64_t>(output_dtype.value())) : out_type;
  const AclTensorWrapper result{output, device::ascend::AclConverter::ConvertType(result_type)};
  const auto a_offset = Allocate({0}, out_type);
  const OptionalTensor b_offset = int_mixed ? std::nullopt : offset;
  const OptionalTensor y_offset = int_mixed ? offset : OptionalTensor(Allocate({0}, out_type));
  constexpr bool transpose = false;
  // Packed A4W4 with a caller-provided scale uses V5 even for an NZ weight.
  const bool a4w4 = left == kNumberTypeInt32 && right == kNumberTypeInt32;
  if (nz && (convert_scale || !a4w4)) {
    DISPATCH_ACLNN(aclnnQuantMatmulWeightNz, a, b, a_scale, b_scale, y_scale, a_offset, b_offset, y_offset, bias,
                   transpose, transpose, group, result);
  } else {
    DISPATCH_ACLNN(aclnnQuantMatmulV5, a, b, a_scale, b_scale, y_scale, a_offset, b_offset, y_offset, bias, transpose,
                   transpose, group, result);
  }
  return output;
}
}  // namespace mindspore::kernel::pyboost
