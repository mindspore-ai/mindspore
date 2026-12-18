/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include <memory>
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
#include "abstract/dshape.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"
#include "infer/ops_func_impl/arange.h"
#include "ops_utils/op_constants.h"
#include "primitive/auto_generate/gen_ops_primitive_a.h"

namespace mindspore::ops {
#define IsNoneOrAnyValue(value_ptr) ((value_ptr->isa<None>()) || (value_ptr->ContainsValueAny()))

TypePtr GetArangeOutputType(const PrimitivePtr &primitive, const TypePtr &start_type, const ValuePtr &dtype_value) {
  MS_EXCEPTION_IF_NULL(start_type);
  if (dtype_value == mindspore::kNone) {
    return *start_type == *kBool ? kInt64 : start_type;
  }
  auto dtype_opt = GetScalarValue<int64_t>(dtype_value);
  MS_CHECK_VALUE(dtype_opt.has_value(), primitive->name() + " error: the dtype argument has no valid value.");
  auto dtype_id = static_cast<TypeId>(dtype_opt.value());
  if (dtype_id == kNumberTypeFloat16 || dtype_id == kNumberTypeFloat32 || dtype_id == kNumberTypeFloat64 ||
      dtype_id == kNumberTypeBFloat16 || dtype_id == kNumberTypeInt32 || dtype_id == kNumberTypeInt64) {
    return TypeIdToType(dtype_id);
  }
  MS_EXCEPTION(ValueError) << "For Arange, the dtype argument must be: "
                           << "int32, int64, float16, float32, float64, or bfloat16, but got "
                           << TypeIdToString(dtype_id) << ".";
}

template <typename T>
int64_t ComputeShapeSize(const ValuePtrList &input_values, bool is_integer_output, bool is_int64_output) {
  auto start_opt = GetScalarValue<T>(input_values[kIndex0]);
  auto end_opt = GetScalarValue<T>(input_values[kIndex1]);
  auto step_opt = GetScalarValue<T>(input_values[kIndex2]);

  if (MS_UNLIKELY(!start_opt.has_value()) || MS_UNLIKELY(!end_opt.has_value()) || MS_UNLIKELY(!step_opt.has_value())) {
    return static_cast<int64_t>(-1);
  }

  auto start = start_opt.value();
  auto end = end_opt.value();
  auto step = step_opt.value();
  auto dstart = static_cast<double>(start);
  auto dend = static_cast<double>(end);
  auto dstep = static_cast<double>(step);

  if (!std::isfinite(dstart) || !std::isfinite(dend)) {
    MS_EXCEPTION(ValueError) << "For Arange, unsupported range: " << dstart << " -> " << dend << ".";
  }
  bool step_positive = dstep > 0;
  bool step_negative = dstep < 0;
  if (!step_positive && !step_negative) {
    MS_EXCEPTION(ValueError) << "For Arange, step must not be zero.";
  }
  if (step_positive && dend < dstart) {
    MS_EXCEPTION(ValueError) << "For Arange, step cannot be positive when end < start.";
  }
  if (step_negative && dend > dstart) {
    MS_EXCEPTION(ValueError) << "For Arange, step cannot be negative when end > start.";
  }
  if (is_integer_output && static_cast<int64_t>(step) == 0) {
    MS_EXCEPTION(ValueError) << "For Arange, step must not be zero after converting to the output dtype.";
  }

  double shape_size = 0;
  if (is_int64_output) {
    auto xstart = static_cast<int64_t>(start);
    auto xend = static_cast<int64_t>(end);
    auto xstep = static_cast<int64_t>(step);
    int64_t sgn = (xstep > 0) - (xstep < 0);
    int64_t numerator = (xend - xstart) + xstep - sgn;
    shape_size = static_cast<double>(numerator / xstep);
  } else {
    shape_size = std::ceil((dend - dstart) / dstep);
  }

  if (shape_size < 0 || shape_size > static_cast<double>(std::numeric_limits<int64_t>::max())) {
    MS_EXCEPTION(ValueError) << "For Arange, invalid size, possible overflow.";
  }
  return static_cast<int64_t>(shape_size);
}

int64_t GetShapeSize(const TypePtr &input_type, const TypePtr &output_type, const ValuePtrList &input_values) {
  MS_EXCEPTION_IF_NULL(input_type);
  MS_EXCEPTION_IF_NULL(output_type);
  bool is_int64_output = *output_type == *kInt64;
  bool is_integer_output = is_int64_output || *output_type == *kInt || *output_type == *kInt32;
  int64_t shape_size = 0;
  if (*input_type == *kBool) {
    shape_size = ComputeShapeSize<bool>(input_values, is_integer_output, is_int64_output);
  } else if ((*input_type == *kInt) || (*input_type == *kInt32)) {
    shape_size = ComputeShapeSize<int32_t>(input_values, is_integer_output, is_int64_output);
  } else if (*input_type == *kInt64) {
    shape_size = ComputeShapeSize<int64_t>(input_values, is_integer_output, is_int64_output);
  } else if ((*input_type == *kFloat) || (*input_type == *kFloat32)) {
    shape_size = ComputeShapeSize<float>(input_values, is_integer_output, is_int64_output);
  } else if (*input_type == *kFloat64) {
    shape_size = ComputeShapeSize<double>(input_values, is_integer_output, is_int64_output);
  } else {
    MS_EXCEPTION(TypeError) << "For Arange, the type of input must be int32, int64, float32, float64 or bool, but got "
                            << TypeIdToString(input_type->type_id()) << ".";
  }
  return shape_size;
}

BaseShapePtr ArangeFuncImpl::InferShape(const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) const {
  ShapeVector out_shape = {};
  auto start_value = input_args[kInputIndex0]->GetValue();
  auto end_value = input_args[kInputIndex1]->GetValue();
  auto step_value = input_args[kInputIndex2]->GetValue();
  auto dtype_value = input_args[kInputIndex3]->GetValue();

  bool is_compile = (IsNoneOrAnyValue(start_value) || IsNoneOrAnyValue(end_value) || IsNoneOrAnyValue(step_value));
  if (is_compile) {
    (void)out_shape.emplace_back(abstract::Shape::kShapeDimAny);
    return std::make_shared<abstract::Shape>(out_shape);
  }

  ValuePtrList input_values = {start_value, end_value, step_value, dtype_value};
  auto input_type = input_args[kInputIndex0]->GetType();
  auto output_type = GetArangeOutputType(primitive, input_type, dtype_value);
  auto shape_size = GetShapeSize(input_type, output_type, input_values);
  if (shape_size < 0) {
    (void)out_shape.emplace_back(abstract::Shape::kShapeDimAny);
    return std::make_shared<abstract::Shape>(out_shape);
  }
  (void)out_shape.emplace_back(shape_size);
  return std::make_shared<abstract::TensorShape>(out_shape);
}

TypePtr ArangeFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  if (input_args[kInputIndex3]->GetType()->isa<TypeNone>()) {
    auto start_type = input_args[kInputIndex0]->GetType();
    MS_EXCEPTION_IF_NULL(start_type);
    if (*start_type == *kBool) {
      return std::make_shared<TensorType>(kInt64);
    }
    return start_type;
  }
  auto dtype_opt = GetScalarValue<int64_t>(input_args[kInputIndex3]->GetValue());
  MS_CHECK_VALUE(dtype_opt.has_value(), primitive->name() + " error: the dtype argument has no valid value.");
  return std::make_shared<TensorType>(TypeIdToType(static_cast<TypeId>(dtype_opt.value())));
}

// simple infer
TypePtrList ArangeFuncImpl::InferType(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  const auto &dtype_value = input_values[kInputIndex3];
  if (dtype_value == mindspore::kNone) {
    const auto &start_value = input_values[kInputIndex0];
    MS_EXCEPTION_IF_NULL(start_value);
    auto out_type = *start_value->type() == *kBool ? kInt64 : start_value->type();
    return {out_type};
  }
  auto dtype_opt = GetScalarValue<int64_t>(dtype_value);
  MS_CHECK_VALUE(dtype_opt.has_value(), primitive->name() + " error: the dtype argument has no valid value.");
  return {TypeIdToType(static_cast<TypeId>(dtype_opt.value()))};
}

ShapeArray ArangeFuncImpl::InferShape(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  const auto &start_value = input_values[kInputIndex0];
  const auto &dtype_value = input_values[kInputIndex3];
  auto start_type = start_value->type();
  auto output_type = GetArangeOutputType(primitive, start_type, dtype_value);
  auto shape_size = GetShapeSize(start_type, output_type, input_values);
  ShapeVector output_shape{shape_size};
  return {output_shape};
}
REGISTER_SIMPLE_INFER(kNameArange, ArangeFuncImpl)
}  // namespace mindspore::ops
