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
#ifndef MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_PYBOOST_FILL_UNINITIALIZED_H_
#define MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_PYBOOST_FILL_UNINITIALIZED_H_

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "base/bfloat16.h"
#include "base/float16.h"
#include "device_address/device_address.h"
#include "ir/dtype.h"
#include "ir/scalar.h"
#include "ir/tensor.h"
#include "utils/device_manager_conf.h"
#include "utils/log_adapter.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
// torch semantics: fill_uninitialized_memory is only effective while
// deterministic algorithms are enabled. MsContext::IsDeterministic resolves
// both the mindspore.set_deterministic API and the legacy
// set_context(deterministic=...) configuration to the same effective bool.
inline bool ShouldFillUninitializedMemory(bool fill_uninitialized_memory, bool deterministic) {
  return fill_uninitialized_memory && deterministic;
}

inline bool ShouldFillUninitializedMemory() {
  auto conf = DeviceManagerConf::GetInstance();
  auto ms_context = MsContext::GetInstance();
  return conf != nullptr && ms_context != nullptr &&
         ShouldFillUninitializedMemory(conf->fill_uninitialized_memory(), ms_context->IsDeterministic());
}

// Same values as torch's deterministicFillUninitializedMemory: NaN for floating
// point and complex, true for bool, maximum representable value for integers.
inline ScalarPtr GetDeterministicFillScalar(TypeId data_type) {
  switch (data_type) {
    case kNumberTypeBool:
      return std::make_shared<BoolImm>(true);
    case kNumberTypeInt8:
      return std::make_shared<Int8Imm>(std::numeric_limits<int8_t>::max());
    case kNumberTypeInt16:
      return std::make_shared<Int16Imm>(std::numeric_limits<int16_t>::max());
    case kNumberTypeInt32:
      return std::make_shared<Int32Imm>(std::numeric_limits<int32_t>::max());
    case kNumberTypeInt64:
      return std::make_shared<Int64Imm>(std::numeric_limits<int64_t>::max());
    case kNumberTypeUInt8:
      return std::make_shared<UInt8Imm>(std::numeric_limits<uint8_t>::max());
    case kNumberTypeUInt16:
      return std::make_shared<UInt16Imm>(std::numeric_limits<uint16_t>::max());
    case kNumberTypeUInt32:
      return std::make_shared<UInt32Imm>(std::numeric_limits<uint32_t>::max());
    case kNumberTypeUInt64:
      return std::make_shared<UInt64Imm>(std::numeric_limits<uint64_t>::max());
    case kNumberTypeFloat16:
      return std::make_shared<FP16Imm>(float16(std::numeric_limits<float>::quiet_NaN()));
    case kNumberTypeBFloat16:
      return std::make_shared<BF16Imm>(bfloat16(std::numeric_limits<float>::quiet_NaN()));
    case kNumberTypeFloat32:
      return std::make_shared<FP32Imm>(std::numeric_limits<float>::quiet_NaN());
    case kNumberTypeFloat64:
    case kNumberTypeDouble:
      return std::make_shared<FP64Imm>(std::numeric_limits<double>::quiet_NaN());
    case kNumberTypeComplex64:
      return std::make_shared<Complex64Imm>(std::complex<float>(std::numeric_limits<float>::quiet_NaN(), 0.0f));
    case kNumberTypeComplex128:
      return std::make_shared<Complex128Imm>(std::complex<double>(std::numeric_limits<double>::quiet_NaN(), 0.0));
    default:
      return nullptr;
  }
}

template <typename T>
inline void FillHostTensorValue(const tensor::TensorPtr &tensor, const T &value) {
  auto address = tensor->device_address();
  if (address == nullptr || address->GetDeviceType() != device::DeviceType::kCPU) {
    return;
  }
  auto ptr = address->GetMutablePtr();
  if (ptr == nullptr) {
    return;
  }
  if (address->GetSize() < tensor->DataNBytes()) {
    MS_LOG(WARNING) << "Skip uninitialized memory fill: device address size " << address->GetSize()
                    << " is smaller than the tensor data size " << tensor->DataNBytes() << ".";
    return;
  }
  auto *data = static_cast<T *>(ptr);
  std::fill(data, data + tensor->DataSize(), value);
}

// Fill one host tensor with the same values torch uses for
// deterministicFillUninitializedMemory: NaN for floating point and complex,
// true for bool, and the maximum representable value for integers.
inline void FillUninitializedHostTensor(const tensor::TensorPtr &tensor) {
  const auto data_type = static_cast<TypeId>(tensor->data_type_c());
  switch (data_type) {
    case kNumberTypeBool:
      FillHostTensorValue<bool>(tensor, true);
      break;
    case kNumberTypeInt8:
      FillHostTensorValue<int8_t>(tensor, std::numeric_limits<int8_t>::max());
      break;
    case kNumberTypeInt16:
      FillHostTensorValue<int16_t>(tensor, std::numeric_limits<int16_t>::max());
      break;
    case kNumberTypeInt32:
      FillHostTensorValue<int32_t>(tensor, std::numeric_limits<int32_t>::max());
      break;
    case kNumberTypeInt64:
      FillHostTensorValue<int64_t>(tensor, std::numeric_limits<int64_t>::max());
      break;
    case kNumberTypeUInt8:
      FillHostTensorValue<uint8_t>(tensor, std::numeric_limits<uint8_t>::max());
      break;
    case kNumberTypeUInt16:
      FillHostTensorValue<uint16_t>(tensor, std::numeric_limits<uint16_t>::max());
      break;
    case kNumberTypeUInt32:
      FillHostTensorValue<uint32_t>(tensor, std::numeric_limits<uint32_t>::max());
      break;
    case kNumberTypeUInt64:
      FillHostTensorValue<uint64_t>(tensor, std::numeric_limits<uint64_t>::max());
      break;
    case kNumberTypeFloat16:
      FillHostTensorValue<float16>(tensor, float16(std::numeric_limits<float>::quiet_NaN()));
      break;
    case kNumberTypeBFloat16:
      FillHostTensorValue<bfloat16>(tensor, bfloat16(std::numeric_limits<float>::quiet_NaN()));
      break;
    case kNumberTypeFloat32:
      FillHostTensorValue<float>(tensor, std::numeric_limits<float>::quiet_NaN());
      break;
    case kNumberTypeFloat64:
    case kNumberTypeDouble:
      FillHostTensorValue<double>(tensor, std::numeric_limits<double>::quiet_NaN());
      break;
    case kNumberTypeComplex64:
      FillHostTensorValue<std::complex<float>>(tensor,
                                               std::complex<float>(std::numeric_limits<float>::quiet_NaN(), 0.0f));
      break;
    case kNumberTypeComplex128:
      FillHostTensorValue<std::complex<double>>(tensor,
                                                std::complex<double>(std::numeric_limits<double>::quiet_NaN(), 0.0));
      break;
    default:
      MS_LOG(WARNING) << "Uninitialized memory fill does not support dtype " << TypeIdToString(data_type)
                      << ", the tensor is left uninitialized.";
      break;
  }
}

// Fill host tensors of empty-like factories directly. Safe to call from a
// device task right after the output memory has been allocated.
inline void FillUninitializedHostOutputs(const std::vector<tensor::TensorPtr> &outputs) {
  for (const auto &output : outputs) {
    if (output == nullptr || output->DataSize() == 0) {
      continue;
    }
    FillUninitializedHostTensor(output);
  }
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_PYBOOST_FILL_UNINITIALIZED_H_
