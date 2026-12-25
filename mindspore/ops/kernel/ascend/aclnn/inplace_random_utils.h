/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_INPLACE_RANDOM_UTILS_H_
#define MINDSPORE_INPLACE_RANDOM_UTILS_H_
#include <limits>
#include "kernel/ascend/aclnn/random_generator.h"
namespace mindspore::kernel {
inline void CheckRandomBounds(TypeId dtype, int64_t from, int64_t to) {
  if (from >= to) {
    MS_EXCEPTION(RuntimeError) << "random_ expects 'from' to be less than 'to', but got from=" << from
                               << " >= to=" << to;
  }
  int64_t low;
  int64_t high;
  switch (dtype) {
    case kNumberTypeFloat16:
      low = -65504;
      high = 65504;
      break;
    case kNumberTypeInt8:
      low = INT8_MIN;
      high = INT8_MAX;
      break;
    case kNumberTypeUInt8:
      low = 0;
      high = UINT8_MAX;
      break;
    case kNumberTypeInt16:
      low = INT16_MIN;
      high = INT16_MAX;
      break;
    case kNumberTypeInt32:
      low = INT32_MIN;
      high = INT32_MAX;
      break;
    case kNumberTypeBool:
      low = 0;
      high = 1;
      break;
    case kNumberTypeInt64:
    case kNumberTypeFloat32:
    case kNumberTypeFloat64:
    case kNumberTypeBFloat16:
      return;  // Every representable int64 bound fits these dtype limits.
    default:
      MS_EXCEPTION(RuntimeError) << "random_ requires an integral, floating-point or boolean tensor.";
  }
  if (from < low || from > high) {
    MS_EXCEPTION(RuntimeError) << "from is out of bounds for " << TypeIdLabel(dtype);
  }
  if (to - 1 < low || to - 1 > high) {
    MS_EXCEPTION(RuntimeError) << "to - 1 is out of bounds for " << TypeIdLabel(dtype);
  }
}

inline int64_t RandomUpperBound(TypeId dtype) {
  switch (dtype) {
    case kNumberTypeFloat16:
      return (1LL << 11) + 1;
    case kNumberTypeBFloat16:
      return (1LL << 8) + 1;
    case kNumberTypeFloat32:
      return (1LL << 24) + 1;
    case kNumberTypeFloat64:
      return (1LL << 53) + 1;
    case kNumberTypeInt8:
      return INT8_MAX;
    case kNumberTypeUInt8:
      return UINT8_MAX;
    case kNumberTypeInt16:
      return INT16_MAX;
    case kNumberTypeInt32:
      return INT32_MAX;
    case kNumberTypeInt64:
      return INT64_MAX;
    case kNumberTypeBool:
      return 1;
    default:
      MS_EXCEPTION(TypeError) << "random_ does not support dtype " << dtype;
  }
}
}  // namespace mindspore::kernel
#endif
