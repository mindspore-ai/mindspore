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

#include "infer/ops_func_impl/npu_rotary_mul_backward.h"
#include <string>
#include "utils/ms_context.h"

namespace mindspore::ops {
namespace {
constexpr int64_t kNpuRotaryMulBackwardInputRank3 = 3;
constexpr int64_t kNpuRotaryMulBackwardInputRank4 = 4;

bool NpuRotaryMulBackwardIsAscend950() {
  const auto soc_version = MsContext::GetInstance()->ascend_soc_version();
  return soc_version.find("ascend950") != std::string::npos;
}

void CheckNpuRotaryMulBackwardRank(const PrimitivePtr &primitive, const std::string &arg_name,
                                   const ShapeVector &shape) {
  if (IsDynamic(shape)) {
    return;
  }
  const auto rank = SizeToLong(shape.size());
  if (rank != kNpuRotaryMulBackwardInputRank3 && rank != kNpuRotaryMulBackwardInputRank4) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', input '" << arg_name
                             << "' should be 3 or 4 dimensional, but got " << rank << "-dimensional.";
  }
}

void CheckNpuRotaryMulBackwardMode(const PrimitivePtr &primitive, const InferInfoPtr &mode_info) {
  if (mode_info->IsNone()) {
    return;
  }
  const auto mode = mode_info->GetScalarValue<std::string>();
  if (!mode.has_value()) {
    return;
  }
  const auto &mode_value = mode.value();
  const bool valid =
    mode_value == "half" || mode_value == "interleave" ||
    (NpuRotaryMulBackwardIsAscend950() && (mode_value == "quarter" || mode_value == "interleave-half"));
  if (!valid) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', 'rotary_mode' should be one of 'half', 'interleave'"
                             << (NpuRotaryMulBackwardIsAscend950() ? ", 'quarter', 'interleave-half'" : "")
                             << ", but got '" << mode_value << "'.";
  }
}

void CheckNpuRotaryMulBackwardFloatDtype(const PrimitivePtr &primitive, const std::string &arg_name, TypeId type) {
  if (type != kNumberTypeFloat16 && type != kNumberTypeBFloat16 && type != kNumberTypeFloat32) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name() << "', input '" << arg_name
                            << "' should be float16, bfloat16 or float32, but got " << TypeIdToString(type) << ".";
  }
}
}  // namespace

ShapeArray NpuRotaryMulBackwardFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                    const InferInfoPtrList &input_infos) const {
  const auto &grad_shape = input_infos[kIndex0]->GetShape();
  const auto &input_shape = input_infos[kIndex1]->GetShape();
  const auto &r1_shape = input_infos[kIndex2]->GetShape();
  const auto &r2_shape = input_infos[kIndex3]->GetShape();
  CheckNpuRotaryMulBackwardRank(primitive, "grad", grad_shape);
  CheckNpuRotaryMulBackwardRank(primitive, "input", input_shape);
  CheckNpuRotaryMulBackwardRank(primitive, "r1", r1_shape);
  CheckNpuRotaryMulBackwardRank(primitive, "r2", r2_shape);
  CheckNpuRotaryMulBackwardMode(primitive, input_infos[kIndex4]);
  return {grad_shape, r1_shape, r2_shape};
}

std::vector<TypeId> NpuRotaryMulBackwardFuncImpl::InferType(const PrimitivePtr &primitive,
                                                            const InferInfoPtrList &input_infos) const {
  const auto grad_type = input_infos[kIndex0]->GetType();
  const auto input_type = input_infos[kIndex1]->GetType();
  const auto r1_type = input_infos[kIndex2]->GetType();
  const auto r2_type = input_infos[kIndex3]->GetType();
  CheckNpuRotaryMulBackwardFloatDtype(primitive, "grad", grad_type);
  CheckNpuRotaryMulBackwardFloatDtype(primitive, "input", input_type);
  CheckNpuRotaryMulBackwardFloatDtype(primitive, "r1", r1_type);
  CheckNpuRotaryMulBackwardFloatDtype(primitive, "r2", r2_type);
  return {input_type, input_type, input_type};
}
}  // namespace mindspore::ops
