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

#include "infer/ops_func_impl/npu_rotary_mul.h"
#include <string>
#include "utils/ms_context.h"

namespace mindspore::ops {
namespace {
constexpr int64_t kRotaryInputRank3 = 3;
constexpr int64_t kRotaryInputRank4 = 4;
constexpr int64_t kRotateRank = 2;

bool IsAscend950() {
  const auto soc_version = MsContext::GetInstance()->ascend_soc_version();
  return soc_version.find("ascend950") != std::string::npos;
}

void CheckRotaryRank(const PrimitivePtr &primitive, const std::string &arg_name, const ShapeVector &shape) {
  if (IsDynamic(shape)) {
    return;
  }
  const auto rank = SizeToLong(shape.size());
  if (rank != kRotaryInputRank3 && rank != kRotaryInputRank4) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', input '" << arg_name
                             << "' should be 3 or 4 dimensional, but got " << rank << "-dimensional.";
  }
}

void CheckRotaryMode(const PrimitivePtr &primitive, const InferInfoPtr &mode_info) {
  if (mode_info->IsNone()) {
    return;
  }
  const auto mode = mode_info->GetScalarValue<std::string>();
  if (!mode.has_value()) {
    return;
  }
  const auto &mode_value = mode.value();
  const bool valid = mode_value == "half" || mode_value == "interleave" ||
                     (IsAscend950() && (mode_value == "quarter" || mode_value == "interleave-half"));
  if (!valid) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', 'rotary_mode' should be one of 'half', 'interleave'"
                             << (IsAscend950() ? ", 'quarter', 'interleave-half'" : "") << ", but got '" << mode_value
                             << "'.";
  }
}

void CheckFloatDtype(const PrimitivePtr &primitive, const std::string &arg_name, TypeId type) {
  if (type != kNumberTypeFloat16 && type != kNumberTypeBFloat16 && type != kNumberTypeFloat32) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name() << "', input '" << arg_name
                            << "' should be float16, bfloat16 or float32, but got " << TypeIdToString(type) << ".";
  }
}
}  // namespace

ShapeArray NpuRotaryMulFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  const auto &x_shape = input_infos[kIndex0]->GetShape();
  const auto &r1_shape = input_infos[kIndex1]->GetShape();
  const auto &r2_shape = input_infos[kIndex2]->GetShape();
  CheckRotaryRank(primitive, "x", x_shape);
  CheckRotaryRank(primitive, "r1", r1_shape);
  CheckRotaryRank(primitive, "r2", r2_shape);
  CheckRotaryMode(primitive, input_infos[kIndex3]);

  const auto &rotate_info = input_infos[kIndex4];
  if (!rotate_info->IsNone()) {
    if (IsAscend950()) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                               << "', the 'rotate' parameter is only supported on Ascend910B/Ascend910_93; please set "
                                  "'rotate' to None or omit it.";
    }
    const auto rotate_shape = rotate_info->GetShape();
    if (!IsDynamic(rotate_shape) && SizeToLong(rotate_shape.size()) != kRotateRank) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', input 'rotate' should be 2 dimensional, but got "
                               << rotate_shape.size() << "-dimensional.";
    }
  }
  return {x_shape};
}

std::vector<TypeId> NpuRotaryMulFuncImpl::InferType(const PrimitivePtr &primitive,
                                                    const InferInfoPtrList &input_infos) const {
  const auto x_type = input_infos[kIndex0]->GetType();
  const auto r1_type = input_infos[kIndex1]->GetType();
  const auto r2_type = input_infos[kIndex2]->GetType();
  CheckFloatDtype(primitive, "x", x_type);
  CheckFloatDtype(primitive, "r1", r1_type);
  CheckFloatDtype(primitive, "r2", r2_type);
  if (!input_infos[kIndex4]->IsNone()) {
    CheckFloatDtype(primitive, "rotate", input_infos[kIndex4]->GetType());
  }
  return {x_type};
}
}  // namespace mindspore::ops
